# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfm inspect --strips`` (per-point patch-strip montage)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from sfmtool.strips import parse_point_specs
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.cli import main


def _hash8(sfmr_path: Path) -> str:
    return SfmrReconstruction.load(str(sfmr_path)).content_xxh128[:8].lower()


def _invoke(args: list[str]):
    return CliRunner().invoke(main, ["inspect", "--strips", *args])


class TestInspectStripsParsing:
    """parse_point_specs: id/range grammar, ordering, validation."""

    def test_range_and_index_ordered_deduped(self, seoul_bull_workspace):
        recon = SfmrReconstruction.load(str(seoul_bull_workspace))
        # Listed order is preserved; the overlapping single index is de-duped.
        result = parse_point_specs(recon, ["3-5", "10", "4"])
        assert result == [3, 4, 5, 10]

    def test_point_id_hash_match(self, seoul_bull_workspace):
        recon = SfmrReconstruction.load(str(seoul_bull_workspace))
        pid = f"pt3d_{recon.content_xxh128[:8].lower()}_7"
        assert parse_point_specs(recon, [pid]) == [7]

    def test_point_id_hash_mismatch_errors(self, seoul_bull_workspace):
        import click

        recon = SfmrReconstruction.load(str(seoul_bull_workspace))
        with pytest.raises(click.UsageError, match="not for this reconstruction"):
            parse_point_specs(recon, ["pt3d_deadbeef_7"])

    def test_out_of_range_errors(self, seoul_bull_workspace):
        import click

        recon = SfmrReconstruction.load(str(seoul_bull_workspace))
        with pytest.raises(click.UsageError, match="out of range"):
            parse_point_specs(recon, [str(recon.point_count)])

    def test_invalid_spec_errors(self, seoul_bull_workspace):
        import click

        recon = SfmrReconstruction.load(str(seoul_bull_workspace))
        with pytest.raises(click.UsageError, match="invalid point spec"):
            parse_point_specs(recon, ["not-a-spec"])


class TestInspectStripsCli:
    """End-to-end CLI rendering for both feature sources."""

    def test_sift_files_writes_montage(self, seoul_bull_workspace, tmp_path):
        out = tmp_path / "new" / "deeper" / "strips.png"  # directories are made
        result = _invoke([str(seoul_bull_workspace), "0-5", "-o", str(out)])
        assert result.exit_code == 0, result.output
        assert "--strips: wrote" in result.output
        assert out.exists() and out.stat().st_size > 0

    def test_point_id_argument(self, seoul_bull_workspace, tmp_path):
        out = tmp_path / "strips.png"
        pid = f"pt3d_{_hash8(seoul_bull_workspace)}_12"
        result = _invoke([str(seoul_bull_workspace), pid, "0-2", "-o", str(out)])
        assert result.exit_code == 0, result.output
        assert out.exists()

    def test_embedded_patches_rendered_as_is(self, seoul_bull_workspace, tmp_path):
        # Convert to embedded_patches (reads .sift), saved back into the workspace
        # so its images still resolve, then render the stored data as is.
        recon = SfmrReconstruction.load(str(seoul_bull_workspace))
        emb = recon.to_embedded_patches(normal="mean_viewing", extent_value=5.0)
        emb_path = seoul_bull_workspace.parent / "embedded.sfmr"
        emb.save(str(emb_path), operation="test")

        out = tmp_path / "strips.png"
        result = _invoke([str(emb_path), "0-5", "-o", str(out)])
        assert result.exit_code == 0, result.output
        assert "embedded_patches" in result.output
        assert out.exists() and out.stat().st_size > 0

    def test_infinity_point_rendered(self, seoul_bull_workspace, tmp_path):
        # Park the most-observed point at infinity (w=0) and render it: the strip
        # view must handle it via the tangent-sphere infinity patch rather than
        # skipping or crashing. The direction runs from the centroid of the
        # camera centres through the point, so it lands in the images that see
        # it whatever the frame's origin.
        import numpy as np

        from sfmtool._pose_math import camera_centers

        recon = SfmrReconstruction.load(str(seoul_bull_workspace))
        counts = np.bincount(
            np.asarray(recon.track_point_indexes), minlength=recon.point_count
        )
        idx = int(np.argmax(counts))
        xyzw = np.asarray(recon.positions_xyzw, dtype=np.float64).copy()
        centres = camera_centers(
            np.asarray(recon.quaternions_wxyz), np.asarray(recon.translations)
        )
        ray = xyzw[idx, :3] - centres.mean(axis=0)
        direction = ray / np.linalg.norm(ray)
        xyzw[idx] = [*direction, 0.0]
        modified = recon.clone_with_changes(positions=xyzw)
        inf_path = seoul_bull_workspace.parent / "with_inf.sfmr"
        modified.save(str(inf_path), operation="test")
        assert np.asarray(SfmrReconstruction.load(str(inf_path)).point_is_at_infinity)[
            idx
        ]

        out = tmp_path / "strips.png"
        result = _invoke([str(inf_path), str(idx), "-o", str(out)])
        assert result.exit_code == 0, result.output
        assert out.exists() and out.stat().st_size > 0

    def test_default_output_path(self, seoul_bull_workspace, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        result = _invoke([str(seoul_bull_workspace), "0-2"])
        assert result.exit_code == 0, result.output
        expected = tmp_path / f"{seoul_bull_workspace.stem}_strips.png"
        assert expected.exists()

    def test_hash_mismatch_cli_error(self, seoul_bull_workspace, tmp_path):
        result = _invoke([str(seoul_bull_workspace), "pt3d_deadbeef_1"])
        assert result.exit_code != 0
        assert "not for this reconstruction" in result.output

    def test_requires_sfmr_target(self, tmp_path):
        bogus = tmp_path / "nope.sift"
        bogus.write_text("x")
        result = _invoke([str(bogus), "0"])
        assert result.exit_code != 0
        assert "requires an existing .sfmr" in result.output

    def test_needs_a_point(self, seoul_bull_workspace):
        result = _invoke([str(seoul_bull_workspace)])
        assert result.exit_code != 0
        assert "needs at least one point" in result.output


def test_strips_options_rejected_without_flag(seoul_bull_sfmr_only):
    result = CliRunner().invoke(
        main, ["inspect", str(seoul_bull_sfmr_only), "-o", "x.png"]
    )
    assert result.exit_code != 0
    assert "only valid with --strips" in result.output


@pytest.mark.parametrize(
    "option", [["--strips-views", "8"], ["--context", "1.0"], ["--context", "0"]]
)
def test_explicit_strips_option_rejected_without_flag(seoul_bull_sfmr_only, option):
    result = CliRunner().invoke(main, ["inspect", str(seoul_bull_sfmr_only), *option])
    assert result.exit_code != 0
    assert "only valid with --strips" in result.output


def test_strips_options_default_with_flag(seoul_bull_sfmr_only, monkeypatch, tmp_path):
    """--strips with no explicit options renders with 8 views and context 1.0."""
    import sfmtool.strips as strips_pkg

    seen = {}

    def fake_render(recon, point_indexes, out_path, *, max_views, context):
        seen.update(max_views=max_views, context=context)

    monkeypatch.setattr(strips_pkg, "render_inspect_strips", fake_render)
    result = _invoke([str(seoul_bull_sfmr_only), "0", "-o", str(tmp_path / "s.png")])
    assert result.exit_code == 0, result.output
    assert seen == {"max_views": 8, "context": 1.0}


def test_normal_offsets_obliquity_geometry(seoul_bull_workspace):
    """The per-view obliquity offset is the tangential part of the unit vector
    toward the camera: 0 fronto-parallel, sin(theta) at angle theta, 1 grazing;
    None at infinity."""
    import math

    import numpy as np

    from sfmtool.strips._solve import _SolveStrips
    from sfmtool.patches import OrientedPatch

    recon = SfmrReconstruction.load(str(seoul_bull_workspace))
    emb = recon.to_embedded_patches(normal="mean_viewing", extent_value=5.0)
    emb_path = seoul_bull_workspace.parent / "embedded_geom.sfmr"
    emb.save(str(emb_path), operation="test")
    engine = _SolveStrips(
        SfmrReconstruction.load(str(emb_path)),
        seoul_bull_workspace.parent,
        patch=32,
        extent_factor=5.0,
    )

    # A finite point with >=3 observations, so we can place three synthetic views.
    counts = {p: len(v) for p, v in engine.obs.items() if engine._w(p) != 0.0}
    pid = max(counts, key=counts.get)
    obs = sorted(engine.obs[pid])[:3]
    assert len(obs) == 3

    # Patch at the origin; build the synthetic cameras from the patch's own axes
    # so the test is independent of the axis convention.
    patch = OrientedPatch.from_center_normal([0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 1])
    n = np.asarray(patch.normal, np.float64)
    u = np.asarray(patch.u_axis, np.float64)
    engine.positions = np.zeros((engine.positions.shape[0], 3))
    engine.centers = [np.zeros(3) for _ in engine.centers]
    engine.centers[obs[0]] = 5.0 * n  # on the normal -> fronto-parallel
    engine.centers[obs[1]] = 5.0 * (
        math.cos(math.radians(30)) * n + math.sin(math.radians(30)) * u
    )  # 30 deg toward +u
    engine.centers[obs[2]] = 5.0 * u  # in-plane -> grazing

    offs = engine._normal_offsets(pid, patch, obs)
    assert math.hypot(*offs[0]) < 1e-6  # fronto-parallel -> centre
    assert abs(math.hypot(*offs[1]) - math.sin(math.radians(30))) < 1e-6
    assert offs[1][0] > 0  # dot lies toward +u (the camera's in-plane direction)
    assert abs(math.hypot(*offs[2]) - 1.0) < 1e-6  # grazing -> box edge

    # A point at infinity has no finite camera-to-surface vector -> no markers.
    engine._w = lambda _pid: 0.0
    assert engine._normal_offsets(pid, patch, obs) == [None, None, None]


class TestInspectStripsRefinement:
    """A sift_files reconstruction's listed points get the grown-plane normal."""

    def test_listed_points_turned_with_bitmaps(self, seoul_bull_workspace):
        import numpy as np

        from sfmtool.strips._inspect import _prepare_from_sift

        recon = SfmrReconstruction.load(str(seoul_bull_workspace))
        at_infinity = np.asarray(recon.point_is_at_infinity)
        listed = [3, 0, 7]
        prepared, images = _prepare_from_sift(recon, listed, at_infinity)
        assert len(images) == recon.image_count

        seed = recon.to_embedded_patches(normal="mean_viewing", extent_value=5.0)
        before = np.asarray(seed.normals)
        after = np.asarray(prepared.normals)
        bitmaps = np.asarray(prepared.patch_bitmaps)
        refs = np.asarray(prepared.reference_observations)
        unlisted = np.setdiff1d(np.arange(recon.point_count), listed)
        # A point not listed keeps its seed normal, no bitmap and no reference.
        np.testing.assert_array_equal(after[unlisted], before[unlisted])
        assert not bitmaps[unlisted].any()
        assert (refs[unlisted] == -1).all()
        # Each listed point here is turned, and gets the bitmap of the reference
        # observation the run wrote.
        for p in listed:
            assert not np.allclose(after[p], before[p])
            assert refs[p] >= 0
            assert bitmaps[p].any()

    def test_prints_mean_agreement(self, seoul_bull_workspace, tmp_path):
        out = tmp_path / "strips.png"
        result = _invoke([str(seoul_bull_workspace), "0-5", "-o", str(out)])
        assert result.exit_code == 0, result.output
        assert "--strips: turned 6 of 6 normals, mean agreement 0." in result.output

    def test_refused_run_keeps_stored_normals(
        self, seoul_bull_workspace, tmp_path, monkeypatch
    ):
        from sfmtool import ops

        def refuse(op_id, recon, params, **kwargs):
            raise ValueError("the reconstruction stores no keypoints")

        monkeypatch.setattr(ops, "run", refuse)
        out = tmp_path / "strips.png"
        result = _invoke([str(seoul_bull_workspace), "0-2", "-o", str(out)])
        assert result.exit_code == 0, result.output
        assert (
            "--strips: kept the stored normals "
            "(the reconstruction stores no keypoints)" in result.output
        )
        assert out.exists()


class TestStripsConversionSize:
    """The strips convert a ``sift_files`` reconstruction at their own working
    size, a half-extent of 2.5 feature sizes (a full edge of 5), whatever the
    embedded-patch default is."""

    @staticmethod
    def _half_extents(recon):
        import numpy as np

        cloud = recon.patches
        return np.asarray([cloud[i].half_extent for i in range(len(cloud))])

    def test_inspect_converts_at_the_strips_size(self, seoul_bull_workspace):
        import numpy as np

        from sfmtool.strips._inspect import _prepare_from_sift

        recon = SfmrReconstruction.load(str(seoul_bull_workspace))
        at_infinity = np.asarray(recon.point_is_at_infinity)
        # No listed point, so the conversion is all that runs.
        prepared, _ = _prepare_from_sift(recon, [], at_infinity)

        expected = self._half_extents(recon.to_embedded_patches(extent_value=2.5))
        np.testing.assert_array_equal(self._half_extents(prepared), expected)
        default = self._half_extents(recon.to_embedded_patches())
        assert not np.allclose(default, expected)

    def test_compare_refine_converts_at_the_strips_size(
        self, seoul_bull_workspace, monkeypatch
    ):
        import numpy as np

        from sfmtool import ops
        from sfmtool.strips._solve import _SolveStrips

        recon = SfmrReconstruction.load(str(seoul_bull_workspace))
        engine = _SolveStrips(
            recon, seoul_bull_workspace.parent, patch=32, extent_factor=2.5
        )
        # Stand-in for the normal step: record the value it is handed.
        seen = {}

        def record(op_id, edited, params, **kwargs):
            seen["recon"] = edited.materialize()[0]
            return SimpleNamespace(values={"points": [], "mean_agreement": None})

        monkeypatch.setattr(ops, "run", record)
        engine.refine([0])

        expected = self._half_extents(recon.to_embedded_patches(extent_value=2.5))
        np.testing.assert_array_equal(self._half_extents(seen["recon"]), expected)
        default = self._half_extents(recon.to_embedded_patches())
        assert not np.allclose(default, expected)


def test_reference_patch_ignores_colour_bytes_at_alpha_0(demo_workspace_once, tmp_path):
    """A stored bitmap's texel whose alpha is 0 carries no colour: with a block
    of such texels in one drawn point's bitmap, and every texel of the other's
    at alpha 0, so that it has no stored bitmap and shows the cross-view
    consensus, the montage is the same whether their colour bytes are 0 or
    not, and differs from the montage with the alpha left as it was. Each
    point's label names the
    reconstruction's content hash, which every change of a bitmap changes, so
    the rows compared leave out the band of text a change of the hash alone
    moves: found from the montage of the zeroed bitmaps against one whose only
    change is to a point not drawn."""
    import numpy as np

    from sfmtool.fileio import read_image_rgb
    from sfmtool.strips import render_inspect_strips

    recon = SfmrReconstruction.load(str(demo_workspace_once))
    bitmaps = np.asarray(recon.patch_bitmaps).copy()
    r = bitmaps.shape[1]
    drawn = [0, 1]
    zeroed = bitmaps.copy()
    zeroed[0, r // 4 : r // 2, r // 4 : r // 2] = 0
    zeroed[1] = 0
    painted = zeroed.copy()
    painted[0, r // 4 : r // 2, r // 4 : r // 2, :3] = 255
    painted[1, ..., :3] = 255
    rehashed = zeroed.copy()
    rehashed[5, 0, 0, :3] ^= 1

    def montage(bmp, name):
        changed = recon.clone_with_changes(patch_bitmaps=bmp)
        out = render_inspect_strips(changed, drawn, tmp_path / f"{name}.png")
        assert out is not None
        return read_image_rgb(out)

    with_zeros = montage(zeroed, "zeroed")
    label = np.nonzero(
        np.any(with_zeros != montage(rehashed, "rehashed"), axis=(1, 2))
    )[0]
    assert 0 < label.max() - label.min() < 40
    keep = np.ones(with_zeros.shape[0], bool)
    keep[max(label.min() - 4, 0) : label.max() + 5] = False
    assert np.array_equal(with_zeros[keep], montage(painted, "painted")[keep])
    assert not np.array_equal(with_zeros[keep], montage(bitmaps, "whole")[keep])
