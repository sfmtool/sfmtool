# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``xform`` steps that drop and add the heavy optional columns.

``--drop-thumbnails``, ``--drop-patch-bitmaps``, ``--add-thumbnails``,
``--add-patch-bitmaps`` and the ``--minimal`` shorthand, end to end on the
17-image seoul_bull reconstruction. The properties under test: the drops keep
every row of everything; ``--add-thumbnails`` rebuilds the column byte for byte
from the ``.sift`` copies first and the photographs second; ``--add-patch-bitmaps`` moves nothing and stores the
reference view's render, the one the sub-pixel refiner renders when it takes no
step; ``--minimal`` writes the smallest file with metadata that
names no machine and no history. See
``specs/cli/reconstruction/xform/xform-command.md``.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.fileio import read_sfmr, read_sfmr_metadata, verify_sfmr
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.cli import main
from sfmtool.sift.file import get_sift_path_from_recon
from sfmtool.xform import (
    AddPatchBitmapsTransform,
    AddThumbnailsTransform,
    DropPatchBitmapsTransform,
    DropThumbnailsTransform,
    LocalizeKeypointsTransform,
    MinimalTransform,
    RefineKeypointsTransform,
)
from sfmtool.xform._arg_parser import (
    parse_add_patch_bitmaps_params,
    parse_minimal_params,
    parse_transform_args,
)
from sfmtool.patches import ImagePyramidSet

from ..conftest import (
    assert_references_name_track_observations,
    mixed_patch_surface,
)


def _run(args: list[str]):
    """Invoke the CLI and require it to succeed."""
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    return result


def _xform(input_path: Path, output_path: Path, *steps: str):
    return _run(["xform", str(input_path), str(output_path), *steps])


@pytest.fixture(scope="module")
def embedded_sfmr_once(seoul_bull_workspace_once, tmp_path_factory) -> Path:
    """An ``embedded_patches`` reconstruction carrying thumbnails (copied from
    the ``.sift`` files when the fixture was built) and 16x16 patch bitmaps.

    Built once, at the root of a copy of the session workspace of its own. Read
    it; a test that writes beside it or changes its workspace takes
    :func:`embedded_sfmr`.
    """
    workspace_dir = tmp_path_factory.mktemp("embedded_workspace")
    shutil.copytree(seoul_bull_workspace_once.parent, workspace_dir, dirs_exist_ok=True)
    out = workspace_dir / "embedded.sfmr"
    # A full patch edge of 5 feature sizes rather than the default 15: at 15,
    # five of the points have a reference tile that reaches past the edge of
    # its photograph, which --add-patch-bitmaps renders and the sub-pixel
    # refiner refuses, so the comparison with the refiner below would not hold.
    _xform(
        workspace_dir / seoul_bull_workspace_once.name,
        out,
        "--to-embedded-patches",
        "extent_value=5",
        "--add-patch-bitmaps",
        "resolution=16",
    )
    # The file records its workspace as the directory it is in, so a copy of
    # that directory loads with the copy as its workspace.
    assert read_sfmr_metadata(out)["workspace"]["relative_path"] == "."
    assert Path(SfmrReconstruction.load(out).workspace_dir).resolve() == (
        workspace_dir.resolve()
    )
    return out


@pytest.fixture
def embedded_sfmr(embedded_sfmr_once, tmp_path_factory) -> Path:
    """A per-test copy of :func:`embedded_sfmr_once`'s whole workspace, which
    loads with the copied workspace as its own."""
    workspace_dir = tmp_path_factory.mktemp("embedded_workspace")
    shutil.copytree(embedded_sfmr_once.parent, workspace_dir, dirs_exist_ok=True)
    return workspace_dir / embedded_sfmr_once.name


# ── Argument grammar ────────────────────────────────────────────────────────


def test_parse_steps_in_command_line_order():
    steps = parse_transform_args(
        [
            "--drop-thumbnails",
            "--drop-patch-bitmaps",
            "--add-thumbnails",
            "--add-patch-bitmaps",
            "--minimal",
        ]
    )
    assert [type(s) for s in steps] == [
        DropThumbnailsTransform,
        DropPatchBitmapsTransform,
        AddThumbnailsTransform,
        AddPatchBitmapsTransform,
        MinimalTransform,
    ]
    # An --add-* before --minimal restores nothing the shorthand dropped.
    assert not steps[2].restores_minimal
    assert not steps[3].restores_minimal


def test_add_after_minimal_is_marked_as_restoring():
    steps = parse_transform_args(
        ["--minimal", "--add-thumbnails", "--add-patch-bitmaps"]
    )
    assert steps[1].restores_minimal
    assert steps[2].restores_minimal


def test_add_patch_bitmaps_params():
    t = parse_add_patch_bitmaps_params("")
    # No resolution: the render follows the reconstruction
    # (`default_bitmap_resolution`).
    assert (t.resolution, t.sampler) == (None, "per_view")
    assert "resolution=the reconstruction's" in t.description()
    t = parse_add_patch_bitmaps_params("resolution=32,sampler=anisotropic")
    assert (t.resolution, t.sampler) == (32, "anisotropic")
    with pytest.raises(Exception, match="Unknown --add-patch-bitmaps key"):
        parse_add_patch_bitmaps_params("max_gn_steps=3")
    with pytest.raises(ValueError):
        parse_add_patch_bitmaps_params("resolution=1")
    with pytest.raises(ValueError):
        parse_add_patch_bitmaps_params("sampler=nearest")


def test_minimal_params():
    assert parse_minimal_params("").workspace_path is None
    assert parse_minimal_params("wspath=.").workspace_path == "."
    # The path is taken as written, so a nested one arrives whole.
    assert parse_minimal_params("wspath=../ws").workspace_path == "../ws"
    with pytest.raises(Exception, match="Unknown --minimal key"):
        parse_minimal_params("workspace_path=.")
    with pytest.raises(Exception, match="expected key=value"):
        parse_minimal_params("wspath")
    with pytest.raises(Exception, match="empty key"):
        parse_minimal_params("=.")


def test_minimal_takes_no_value_a_bare_one_or_a_joined_one():
    bare = parse_transform_args(["--minimal", "--add-thumbnails"])
    assert isinstance(bare[0], MinimalTransform)
    assert bare[0].workspace_path is None
    assert bare[1].restores_minimal
    assert parse_transform_args(["--minimal", "wspath=."])[0].workspace_path == "."
    assert parse_transform_args(["--minimal=wspath=."])[0].workspace_path == "."


def test_add_patch_bitmaps_takes_a_bare_or_joined_value():
    bare = parse_transform_args(["--add-patch-bitmaps", "--drop-thumbnails"])
    assert bare[0].resolution is None
    assert isinstance(bare[1], DropThumbnailsTransform)
    joined = parse_transform_args(["--add-patch-bitmaps=resolution=12"])
    assert joined[0].resolution == 12


# ── Thumbnails ──────────────────────────────────────────────────────────────


def test_drop_then_add_thumbnails_reproduces_the_bytes(embedded_sfmr, tmp_path):
    # The input's thumbnails were copied out of the `.sift` files, and adding
    # them back reads those same `.sift` copies first.
    dropped = tmp_path / "dropped.sfmr"
    _xform(embedded_sfmr, dropped, "--drop-thumbnails")
    assert read_sfmr(dropped)["thumbnails_y_x_rgb"] is None
    ok, errors = verify_sfmr(dropped)
    assert ok, errors

    restored = embedded_sfmr.with_name("restored.sfmr")
    _xform(dropped, restored, "--add-thumbnails")
    before = read_sfmr(embedded_sfmr)
    after = read_sfmr(restored)
    assert after["thumbnails_y_x_rgb"] is not None
    np.testing.assert_array_equal(
        after["thumbnails_y_x_rgb"], before["thumbnails_y_x_rgb"]
    )


def test_add_thumbnails_from_the_photographs_reproduces_the_bytes(embedded_sfmr):
    # With no `.sift` to read, every row is the photograph's decode and resize,
    # which is what the extractor wrote into the `.sift` in the first place.
    recon = SfmrReconstruction.load(embedded_sfmr)
    original = np.asarray(recon.thumbnails_y_x_rgb).copy()
    for name in recon.image_names:
        get_sift_path_from_recon(recon, name).unlink()
    rebuilt = AddThumbnailsTransform().apply(DropThumbnailsTransform().apply(recon))
    np.testing.assert_array_equal(np.asarray(rebuilt.thumbnails_y_x_rgb), original)


def test_add_thumbnails_on_sift_files_reproduces_the_bytes(
    seoul_bull_workspace,
):
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    original = np.asarray(recon.thumbnails_y_x_rgb).copy()
    rebuilt = AddThumbnailsTransform().apply(DropThumbnailsTransform().apply(recon))
    np.testing.assert_array_equal(np.asarray(rebuilt.thumbnails_y_x_rgb), original)


def test_drop_thumbnails_keeps_every_row(embedded_sfmr_once, tmp_path):
    out = tmp_path / "dropped.sfmr"
    _xform(embedded_sfmr_once, out, "--drop-thumbnails")
    before, after = read_sfmr(embedded_sfmr_once), read_sfmr(out)
    for key in (
        "positions_xyzw",
        "keypoints_xy",
        "image_indexes",
        "point_indexes",
        "patch_u_halfvec_xyz",
        "patch_bitmaps_y_x_rgba",
    ):
        np.testing.assert_array_equal(after[key], before[key])
    assert after["image_names"] == before["image_names"]


def test_add_thumbnails_is_a_no_op_when_present(embedded_sfmr_once, capsys):
    recon = SfmrReconstruction.load(embedded_sfmr_once)
    out = AddThumbnailsTransform().apply(recon)
    assert "already present" in capsys.readouterr().out
    np.testing.assert_array_equal(
        np.asarray(out.thumbnails_y_x_rgb), np.asarray(recon.thumbnails_y_x_rgb)
    )


def test_a_verified_sift_is_read_before_the_photograph(embedded_sfmr, capsys):
    # Image 3's photograph is replaced by another of the capture, which would
    # fail its hash check if it were read; its `.sift` is read first, so it
    # never is.
    recon = SfmrReconstruction.load(embedded_sfmr)
    original = np.asarray(recon.thumbnails_y_x_rgb).copy()
    workspace = Path(recon.workspace_dir)
    shutil.copy(workspace / recon.image_names[7], workspace / recon.image_names[3])
    rebuilt = AddThumbnailsTransform().apply(DropThumbnailsTransform().apply(recon))
    np.testing.assert_array_equal(np.asarray(rebuilt.thumbnails_y_x_rgb), original)
    assert (
        "17 from verified .sift copies, 0 from photographs" in capsys.readouterr().out
    )


def test_a_missing_photograph_is_read_from_its_verified_sift(embedded_sfmr):
    recon = SfmrReconstruction.load(embedded_sfmr)
    # The copy is its own workspace, not the shared file's, which still exists.
    assert Path(recon.workspace_dir).resolve() == embedded_sfmr.parent.resolve()
    original = np.asarray(recon.thumbnails_y_x_rgb).copy()
    (Path(recon.workspace_dir) / recon.image_names[3]).unlink()
    rebuilt = AddThumbnailsTransform().apply(DropThumbnailsTransform().apply(recon))
    np.testing.assert_array_equal(np.asarray(rebuilt.thumbnails_y_x_rgb), original)


def test_a_sift_that_is_not_the_images_falls_back_to_the_photograph(
    embedded_sfmr, capsys
):
    # Image 2's `.sift` is replaced by image 7's, whose recorded photograph
    # hash is not image 2's: it is passed over, and the photograph is read.
    recon = SfmrReconstruction.load(embedded_sfmr)
    original = np.asarray(recon.thumbnails_y_x_rgb).copy()
    shutil.copy(
        get_sift_path_from_recon(recon, recon.image_names[7]),
        get_sift_path_from_recon(recon, recon.image_names[2]),
    )
    rebuilt = AddThumbnailsTransform().apply(DropThumbnailsTransform().apply(recon))
    np.testing.assert_array_equal(np.asarray(rebuilt.thumbnails_y_x_rgb), original)
    assert (
        "16 from verified .sift copies, 1 from photographs" in capsys.readouterr().out
    )


def test_a_missing_photograph_with_no_sift_fails_naming_it(embedded_sfmr):
    recon = SfmrReconstruction.load(embedded_sfmr)
    name = recon.image_names[5]
    (Path(recon.workspace_dir) / name).unlink()
    get_sift_path_from_recon(recon, name).unlink()
    bare = DropThumbnailsTransform().apply(recon)
    with pytest.raises(ValueError, match=r"1 of 17 images") as error:
        AddThumbnailsTransform().apply(bare)
    assert name in str(error.value)


def test_a_different_photograph_fails_naming_it(embedded_sfmr):
    recon = SfmrReconstruction.load(embedded_sfmr)
    workspace = Path(recon.workspace_dir)
    name = recon.image_names[2]
    # Another photograph of the capture in its place: decodable, and not the one
    # the reconstruction was built from. Its `.sift` is gone, so the photograph
    # is what is read.
    shutil.copy(workspace / recon.image_names[7], workspace / name)
    get_sift_path_from_recon(recon, name).unlink()
    bare = DropThumbnailsTransform().apply(recon)
    with pytest.raises(ValueError, match="image_file_hashes") as error:
        AddThumbnailsTransform().apply(bare)
    assert name in str(error.value)


# ── Patch bitmaps ───────────────────────────────────────────────────────────


def test_drop_patch_bitmaps_keeps_frames_and_normals(embedded_sfmr_once, tmp_path):
    out = tmp_path / "no_bitmaps.sfmr"
    _xform(embedded_sfmr_once, out, "--drop-patch-bitmaps")
    before, after = read_sfmr(embedded_sfmr_once), read_sfmr(out)
    assert after["patch_bitmaps_y_x_rgba"] is None
    # The references stay: they name the observation each bitmap is to be
    # rendered from again.
    assert np.any(before["reference_observations"] >= 0)
    for key in (
        "patch_u_halfvec_xyz",
        "patch_v_halfvec_xyz",
        "normals_xyz",
        "reference_observations",
    ):
        np.testing.assert_array_equal(after[key], before[key])
    np.testing.assert_array_equal(
        after["thumbnails_y_x_rgb"], before["thumbnails_y_x_rgb"]
    )
    ok, errors = verify_sfmr(out)
    assert ok, errors


def test_drop_then_add_patch_bitmaps_reproduces_them(embedded_sfmr_once, tmp_path):
    dropped = tmp_path / "dropped.sfmr"
    again = tmp_path / "again.sfmr"
    _xform(embedded_sfmr_once, dropped, "--drop-patch-bitmaps")
    _xform(dropped, again, "--add-patch-bitmaps", "resolution=16")
    before, after = read_sfmr(embedded_sfmr_once), read_sfmr(again)
    np.testing.assert_array_equal(
        after["reference_observations"], before["reference_observations"]
    )
    np.testing.assert_array_equal(
        after["patch_bitmaps_y_x_rgba"], before["patch_bitmaps_y_x_rgba"]
    )


def test_add_patch_bitmaps_renders_from_the_stored_references(embedded_sfmr_once):
    """A point with a stored reference is rendered from it and keeps it; only
    a point at -1 gets the reference-view rule's pick."""
    recon = SfmrReconstruction.load(embedded_sfmr_once)
    picked = np.asarray(recon.reference_observations)
    counts = np.asarray(recon.observation_counts).astype(np.int64)
    # Every other picked point names another observation of its track; the
    # rest go to -1, as a file with no references chosen has them.
    stored = np.full_like(picked, -1)
    moved = (picked >= 0) & (np.arange(len(picked)) % 2 == 1)
    stored[moved] = ((picked[moved] + 1) % counts[moved]).astype(np.int32)
    assert moved.any()
    bare = DropPatchBitmapsTransform().apply(recon)
    bare = bare.clone_with_changes(reference_observations=stored)
    added = AddPatchBitmapsTransform(resolution=16).apply(bare)

    refs = np.asarray(added.reference_observations)
    np.testing.assert_array_equal(refs[moved], stored[moved])
    np.testing.assert_array_equal(refs[~moved], picked[~moved])
    before = np.asarray(recon.patch_bitmaps)
    after = np.asarray(added.patch_bitmaps)
    np.testing.assert_array_equal(after[~moved], before[~moved])
    differs = np.any(after[moved] != before[moved], axis=(1, 2, 3))
    assert differs.mean() > 0.5, differs.mean()


def test_drop_patch_bitmaps_is_a_no_op_without_them(seoul_bull_workspace, capsys):
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    out = DropPatchBitmapsTransform().apply(recon)
    assert "No patch bitmaps to drop" in capsys.readouterr().out
    assert out.point_count == recon.point_count


def test_add_patch_bitmaps_moves_nothing_and_stores_the_reference_view_render(
    embedded_sfmr_once,
):
    """The step stores each point's reference-view render and names its
    reference observation, as the sub-pixel refiner does when it takes no
    Gauss-Newton step and so moves no keypoint."""
    recon = SfmrReconstruction.load(embedded_sfmr_once)
    # The fixture's file, written through the CLI, names an observation of each
    # point's own track.
    assert_references_name_track_observations(recon)
    bare = DropPatchBitmapsTransform().apply(recon)
    added = AddPatchBitmapsTransform(resolution=16).apply(bare)

    assert added.patch_bitmap_resolution == 16
    refs = assert_references_name_track_observations(added)
    np.testing.assert_array_equal(
        np.asarray(added.keypoints_xy), np.asarray(recon.keypoints_xy)
    )
    np.testing.assert_array_equal(
        np.asarray(added.positions), np.asarray(recon.positions)
    )
    np.testing.assert_array_equal(
        np.asarray(added.track_point_indexes), np.asarray(recon.track_point_indexes)
    )

    # The sub-pixel refiner with no Gauss-Newton step renders the same bitmaps
    # and picks the same reference images, reached here through its own
    # per-patch loop rather than the cloud form the step calls.
    images = ImagePyramidSet.read(bare)
    unmoved = bare.patches.refine_keypoints(
        bare, images, resolution=16, max_gn_steps=0, render_bitmaps=True
    )
    expected = np.zeros_like(np.asarray(added.patch_bitmaps))
    track_images = np.asarray(added.track_image_indexes)
    offsets = np.concatenate([[0], np.cumsum(added.observation_counts)[:-1]]).astype(
        int
    )
    bare_keypoints = np.asarray(bare.keypoints_xy)
    bare_points = np.asarray(bare.track_point_indexes)
    for entry in unmoved:
        point = int(entry["point_index"])
        reference_image = entry["reference_image"]
        if refs[point] < 0:
            assert reference_image is None, f"point {point}"
        else:
            assert reference_image == track_images[offsets[point] + refs[point]], (
                f"point {point}"
            )
        np.testing.assert_array_equal(
            np.asarray(entry["keypoints"], dtype=np.float32).reshape(-1, 2),
            bare_keypoints[bare_points == entry["point_index"]],
        )
        if entry["bitmap"] is not None:
            expected[int(entry["point_index"])] = entry["bitmap"]
    np.testing.assert_array_equal(np.asarray(added.patch_bitmaps), expected)


def test_add_patch_bitmaps_is_a_no_op_when_present(embedded_sfmr_once, capsys):
    recon = SfmrReconstruction.load(embedded_sfmr_once)
    out = AddPatchBitmapsTransform().apply(recon)
    assert "already present" in capsys.readouterr().out
    assert out.patch_bitmap_resolution == 16


def test_add_patch_bitmaps_requires_embedded_patches(seoul_bull_workspace):
    args = [
        "xform",
        str(seoul_bull_workspace),
        str(seoul_bull_workspace.with_name("out.sfmr")),
        "--add-patch-bitmaps",
    ]
    result = CliRunner().invoke(main, args)
    assert result.exit_code != 0
    assert "embedded_patches" in result.output


# ── --minimal ───────────────────────────────────────────────────────────────


def test_minimal_writes_the_whole_reconstruction_and_no_history(embedded_sfmr):
    source = embedded_sfmr
    out_dir = embedded_sfmr.parent / "published"
    out = out_dir / "minimal.sfmr"
    _xform(source, out, "--minimal")

    before, after = read_sfmr(source), read_sfmr(out)
    assert after["thumbnails_y_x_rgb"] is None
    assert after["patch_bitmaps_y_x_rgba"] is None
    meta = after["metadata"]
    assert meta["workspace"]["absolute_path"] == ""
    assert meta["workspace"]["relative_path"] == ".."
    assert meta["tool_options"] == {
        "transforms": ["Minimal (drop patch bitmaps and thumbnails; minimal metadata)"]
    }
    assert meta["operation"] == "xform"
    assert meta["tool"] == "sfmtool"
    for key in (
        "positions_xyzw",
        "colors_rgb",
        "quaternions_wxyz",
        "translations_xyz",
        "keypoints_xy",
        "image_indexes",
        "point_indexes",
        "patch_u_halfvec_xyz",
        "patch_v_halfvec_xyz",
        "normals_xyz",
        "reference_observations",
    ):
        np.testing.assert_array_equal(after[key], before[key])
    assert after["image_file_hashes"] == before["image_file_hashes"]
    assert after["image_names"] == before["image_names"]
    assert out.stat().st_size < source.stat().st_size / 10
    ok, errors = verify_sfmr(out)
    assert ok, errors
    # The relative path alone finds the workspace.
    assert (
        Path(SfmrReconstruction.load(out).workspace_dir).resolve()
        == embedded_sfmr.parent.resolve()
    )


def test_minimal_then_add_thumbnails_keeps_them_and_minimal_metadata(
    embedded_sfmr, tmp_path
):
    out = embedded_sfmr.with_name("minimal_thumbs.sfmr")
    result = _xform(embedded_sfmr, out, "--minimal", "--add-thumbnails")
    assert "after --minimal" in result.output
    before, after = read_sfmr(embedded_sfmr), read_sfmr(out)
    np.testing.assert_array_equal(
        after["thumbnails_y_x_rgb"], before["thumbnails_y_x_rgb"]
    )
    assert after["patch_bitmaps_y_x_rgba"] is None
    assert after["metadata"]["workspace"]["absolute_path"] == ""
    assert list(after["metadata"]["tool_options"]) == ["transforms"]


def test_minimal_twice_has_one_content_hash(embedded_sfmr):
    first = embedded_sfmr.with_name("minimal_a.sfmr")
    second = embedded_sfmr.with_name("minimal_b.sfmr")
    _xform(embedded_sfmr, first, "--minimal")
    _xform(embedded_sfmr, second, "--minimal")
    assert (
        SfmrReconstruction.load(first).content_xxh128
        == SfmrReconstruction.load(second).content_xxh128
    )


def test_minimal_states_the_workspace_path(embedded_sfmr):
    # The motivating case: a ground truth written inside its own workspace, to be
    # checked in there, records the workspace it sits in.
    out = embedded_sfmr.parent / "ground_truth.sfmr"
    _xform(embedded_sfmr, out, "--minimal", "wspath=.")

    meta = read_sfmr_metadata(out)
    assert meta["workspace"]["relative_path"] == "."
    assert meta["workspace"]["absolute_path"] == ""
    # The description is the record of the invocation, so it names the statement.
    assert meta["tool_options"]["transforms"] == [
        "Minimal (drop patch bitmaps and thumbnails; minimal metadata; "
        "workspace path '.')"
    ]
    # The stated path alone finds the workspace.
    loaded = Path(SfmrReconstruction.load(out).workspace_dir)
    assert loaded.resolve() == embedded_sfmr.parent.resolve()


def test_minimal_states_the_path_a_measurement_would_not_produce(embedded_sfmr):
    # Written to a staging directory inside the workspace, for a file whose home
    # is the workspace root: measuring would record "..", and the statement wins.
    out = embedded_sfmr.parent / "staging" / "ground_truth.sfmr"
    _xform(embedded_sfmr, out, "--minimal", "wspath=.")
    assert read_sfmr_metadata(out)["workspace"]["relative_path"] == "."


def test_minimal_with_a_joined_workspace_path(embedded_sfmr):
    out = embedded_sfmr.parent / "joined.sfmr"
    _xform(embedded_sfmr, out, "--minimal=wspath=.")
    assert read_sfmr_metadata(out)["workspace"]["relative_path"] == "."


# ── inspect ─────────────────────────────────────────────────────────────────


def test_inspect_reports_the_heavy_columns(embedded_sfmr):
    full = _run(["inspect", str(embedded_sfmr)]).output
    assert "Thumbnails:     yes" in full
    assert "Patch bitmaps:  16x16" in full

    minimal = embedded_sfmr.with_name("minimal_inspect.sfmr")
    _xform(embedded_sfmr, minimal, "--minimal")
    bare = _run(["inspect", str(minimal)]).output
    assert "Thumbnails:     no" in bare
    assert "Patch bitmaps:  no" in bare

    verbose = _run(["inspect", "-v", str(minimal)]).output
    assert "Absolute path: (none recorded)" in verbose
    assert "Thumbnails: no" in verbose


# ── The patch surface through the bitmap and keypoint steps ─────────────────


def _surfaced(path: Path, r: int, *, drop_bitmaps: bool) -> SfmrReconstruction:
    """The file at ``path`` with a patch surface at ``r`` of measured and
    unmeasured points, its bitmaps dropped first where asked (a surface
    shares the bitmaps' resolution)."""
    recon = SfmrReconstruction.load(path)
    if drop_bitmaps:
        recon = DropPatchBitmapsTransform().apply(recon)
    heights, bits, status = mixed_patch_surface(read_sfmr(path), r)
    return recon.clone_with_changes(
        patch_height_codes_y_x=heights,
        patch_visibility_y_x_bits=bits,
        patch_surface_status=status,
    )


def _assert_surface(out: SfmrReconstruction, recon: SfmrReconstruction) -> None:
    assert out.patch_surface_resolution == recon.patch_surface_resolution
    np.testing.assert_array_equal(
        out.patch_height_codes_y_x, recon.patch_height_codes_y_x
    )
    np.testing.assert_array_equal(
        out.patch_visibility_y_x_bits, recon.patch_visibility_y_x_bits
    )
    np.testing.assert_array_equal(out.patch_surface_status, recon.patch_surface_status)


def _without_surface(recon: SfmrReconstruction) -> SfmrReconstruction:
    return recon.clone_with_changes(
        patch_height_codes_y_x=None,
        patch_visibility_y_x_bits=None,
        patch_surface_status=None,
    )


def _assert_bitmaps_follow_the_surface(
    out: SfmrReconstruction, flat: SfmrReconstruction
) -> None:
    """``out``'s bitmaps are those of a value with a patch surface, ``flat``'s
    those the same step wrote for the same value without one. An unmeasured
    point's row is the flat render's, byte for byte. A measured point's row
    holds no colour (``[0, 0, 0, 0]``) at its excluded texels and at the
    included texels its reference observation's bits mark unseen, and its
    colour moves with the heights."""
    np.testing.assert_array_equal(
        out.reference_observations, flat.reference_observations
    )
    r = out.patch_surface_resolution
    bitmaps = np.asarray(out.patch_bitmaps)
    flat_bitmaps = np.asarray(flat.patch_bitmaps)
    heights = np.asarray(out.patch_height_codes_y_x).reshape(-1, r * r)
    status = np.asarray(out.patch_surface_status)
    bits = np.unpackbits(
        np.asarray(out.patch_visibility_y_x_bits), axis=1, bitorder="little"
    )[:, : r * r].astype(bool)
    offsets = np.searchsorted(
        np.asarray(out.track_point_indexes), np.arange(out.point_count)
    )
    references = np.asarray(out.reference_observations)
    unmeasured = np.flatnonzero(status == 0)
    np.testing.assert_array_equal(bitmaps[unmeasured], flat_bitmaps[unmeasured])
    moved = 0
    for p in np.flatnonzero((status == 1) & (references >= 0)):
        row = bitmaps[p].reshape(r * r, 4)
        if not row.any():
            continue
        seen = bits[offsets[p] + references[p]]
        dark = (heights[p] == -128) | ~seen
        assert dark.any(), p
        assert not row[dark].any(), p
        moved += not np.array_equal(
            row[:, :3], flat_bitmaps[p].reshape(r * r, 4)[:, :3]
        )
    assert moved > 10, moved


def test_add_patch_bitmaps_renders_at_the_surface_s_resolution_and_keeps_it(
    embedded_sfmr_once,
):
    """With no resolution asked for, the bitmaps are rendered at the patch
    surface's resolution and every row is kept; a resolution asked for that is
    not the surface's leaves every patch unmeasured at it."""
    recon = _surfaced(embedded_sfmr_once, 12, drop_bitmaps=True)
    added = AddPatchBitmapsTransform().apply(recon)
    assert added.patch_bitmap_resolution == 12
    _assert_surface(added, recon)
    # The bitmaps follow the surface (``PatchCloud.render_bitmaps``).
    flat = AddPatchBitmapsTransform(resolution=12).apply(_without_surface(recon))
    _assert_bitmaps_follow_the_surface(added, flat)

    at_8 = AddPatchBitmapsTransform(resolution=8).apply(recon)
    assert at_8.patch_bitmap_resolution == 8
    assert at_8.patch_surface_resolution == 8
    assert not at_8.patch_height_codes_y_x.any()
    assert not at_8.patch_surface_status.any()


def test_refine_keypoints_runs_at_the_surface_s_resolution_and_keeps_it(
    embedded_sfmr_once,
):
    """The refinement moves keypoints, not patch frames, so at the surface's
    resolution every row is kept, and the bitmaps it writes follow the
    surface. A measured point's views are refined through its surface, so
    some of its keypoints land elsewhere than on the flat square; an
    unmeasured point's land exactly where they do without a surface."""
    recon = _surfaced(embedded_sfmr_once, 12, drop_bitmaps=True)
    refined = RefineKeypointsTransform(max_gn_steps=2).apply(recon)
    assert refined.patch_bitmap_resolution == 12
    assert not np.array_equal(refined.keypoints_xy, recon.keypoints_xy)
    _assert_surface(refined, recon)
    flat = RefineKeypointsTransform(max_gn_steps=2, resolution=12).apply(
        _without_surface(recon)
    )
    measured = np.asarray(recon.patch_surface_status)[
        np.asarray(recon.track_point_indexes)
    ].astype(bool)
    kp, flat_kp = np.asarray(refined.keypoints_xy), np.asarray(flat.keypoints_xy)
    assert (~measured).any() and measured.any()
    np.testing.assert_array_equal(flat_kp[~measured], kp[~measured])
    assert not np.array_equal(flat_kp[measured], kp[measured])
    _assert_bitmaps_follow_the_surface(refined, flat)


def test_localize_keypoints_keeps_the_surface_of_every_survivor(embedded_sfmr_once):
    """The compaction culls points and rebuilds the tracks, and names each
    survivor's source point, so each keeps its height row and each kept
    observation its bits."""
    recon = _surfaced(embedded_sfmr_once, 16, drop_bitmaps=False)
    out = LocalizeKeypointsTransform(resolution=12).apply(recon)
    old_xyzw = np.asarray(recon.positions_xyzw)
    old_points = np.asarray(recon.track_point_indexes)
    old_images = np.asarray(recon.track_image_indexes)
    new_points = np.asarray(out.track_point_indexes)
    new_images = np.asarray(out.track_image_indexes)
    checked = 0
    for q, xyzw in enumerate(np.asarray(out.positions_xyzw)):
        # The survivors keep their positions; a position two points share
        # does not say which one survived, so such a point is not read.
        sources = np.flatnonzero((old_xyzw == xyzw).all(axis=1))
        if len(sources) != 1:
            continue
        p = int(sources[0])
        np.testing.assert_array_equal(
            out.patch_height_codes_y_x[q], recon.patch_height_codes_y_x[p]
        )
        assert out.patch_surface_status[q] == recon.patch_surface_status[p], q
        for k in np.flatnonzero(new_points == q):
            (j,) = np.flatnonzero((old_points == p) & (old_images == new_images[k]))
            np.testing.assert_array_equal(
                out.patch_visibility_y_x_bits[k], recon.patch_visibility_y_x_bits[j]
            )
            checked += 1
    assert checked > out.observation_count // 2, (checked, out.observation_count)
    assert out.observation_count < recon.observation_count


def test_a_moved_frame_keeps_its_bitmap_until_a_render_follows_the_new_surface(
    embedded_sfmr_once,
):
    """An edit that moves patch frames without rendering keeps every bitmap,
    the render as of the last render, while the carry rule resamples a
    measured patch moved by a texel and leaves one moved far unmeasured. The
    next render follows the surface each point then holds: the resampled one
    through its new rows, the unmeasured one flat."""
    r = 16
    recon = _surfaced(embedded_sfmr_once, r, drop_bitmaps=True)
    rendered = AddPatchBitmapsTransform().apply(recon)
    data = read_sfmr(embedded_sfmr_once)
    u, v = data["patch_u_halfvec_xyz"], data["patch_v_halfvec_xyz"]
    u_axis = u / np.linalg.norm(u, axis=1, keepdims=True).clip(1e-30)
    half_extent = np.sqrt(np.linalg.norm(np.cross(u, v), axis=1))
    status = np.asarray(rendered.patch_surface_status)
    references = np.asarray(rendered.reference_observations)
    finite = np.asarray(rendered.positions_xyzw)[:, 3] != 0.0
    measured = np.flatnonzero(finite & (status == 1) & (references >= 0))
    slid, far = measured[0::2][:10], measured[1::2][:10]
    xyzw = np.asarray(rendered.positions_xyzw).copy()
    xyzw[slid, :3] += (2.0 / r) * half_extent[slid, None] * u_axis[slid]
    xyzw[far, :3] += 10.0 * half_extent[far, None] * u_axis[far]
    moved = rendered.clone_with_changes(positions=xyzw)
    # The bitmaps are kept as they were rendered.
    np.testing.assert_array_equal(moved.patch_bitmaps, rendered.patch_bitmaps)
    assert (np.asarray(moved.patch_surface_status)[slid] == 1).all()
    assert (np.asarray(moved.patch_surface_status)[far] == 0).all()
    # A render after it follows the carried surface.
    again = AddPatchBitmapsTransform().apply(DropPatchBitmapsTransform().apply(moved))
    flat = AddPatchBitmapsTransform(resolution=r).apply(
        _without_surface(DropPatchBitmapsTransform().apply(moved))
    )
    _assert_bitmaps_follow_the_surface(again, flat)
    np.testing.assert_array_equal(
        np.asarray(again.patch_bitmaps)[far], np.asarray(flat.patch_bitmaps)[far]
    )
    heights = np.asarray(again.patch_height_codes_y_x)
    for p in slid:
        row = np.asarray(again.patch_bitmaps)[p]
        assert not np.array_equal(row, np.asarray(rendered.patch_bitmaps)[p]), p
        # The texels the resample excluded carry no colour.
        assert not row[heights[p] == -128].any(), p
