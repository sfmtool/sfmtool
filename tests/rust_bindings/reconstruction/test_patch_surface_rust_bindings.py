# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The patch surface on ``SfmrReconstruction``: read-only views named after
the ``sfmtool.fileio`` keys, ``clone_with_changes`` taking the three columns
together or dropping them, and every edit keeping an unmeasured patch
unmeasured, and keeping a measured patch's rows where its patch frame is
unchanged or moved by less than the keep threshold, resampling them into a
frame that moved further, and leaving the patch unmeasured where the
resample leaves less than half of its included texels."""

import numpy as np
import pytest

from sfmtool.fileio import read_sfmr
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import mixed_patch_surface, points_with_a_patch_surface

R = 4


@pytest.fixture
def surfaced(seoul_bull_ground_truth_sfmr):
    """The seoul_bull ground truth with a patch surface of measured and
    unmeasured points, and the dict it was built from."""
    data = read_sfmr(seoul_bull_ground_truth_sfmr)
    heights, bits, status = mixed_patch_surface(data, R)
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr).clone_with_changes(
        patch_height_codes_y_x=heights,
        patch_visibility_y_x_bits=bits,
        patch_surface_status=status,
    )
    return recon, data


def _frames(data):
    """Each point's unit normal and half-extent, from its patch frame."""
    u = data["patch_u_halfvec_xyz"].astype(np.float64)
    v = data["patch_v_halfvec_xyz"].astype(np.float64)
    n = np.cross(u, v)
    area = np.linalg.norm(n, axis=1)
    with np.errstate(all="ignore"):
        return n / area[:, None], np.sqrt(area), u / np.linalg.norm(u, axis=1)[:, None]


def _default_rows(recon, data):
    """The rows of every point and observation of `recon`, whose patch frames
    are `data`'s, were each point unmeasured."""
    has = points_with_a_patch_surface(data)
    heights = np.zeros((recon.point_count, R, R), dtype=np.int8)
    bits = np.zeros((recon.observation_count, 2), dtype=np.uint8)
    bits[has[recon.track_point_indexes]] = 0xFF
    return heights, bits


def _surface(data):
    heights, bits, status = mixed_patch_surface(data, R)
    return {
        "patch_height_codes_y_x": heights,
        "patch_visibility_y_x_bits": bits,
        "patch_surface_status": status,
    }


class TestGettersAndClone:
    def test_the_getters_are_read_only_views(self, surfaced):
        recon, data = surfaced
        heights, bits, status = mixed_patch_surface(data, R)
        assert recon.patch_surface_resolution == R
        assert (status == 0).any() and (status == 1).any()
        for got, want in [
            (recon.patch_height_codes_y_x, heights),
            (recon.patch_visibility_y_x_bits, bits),
            (recon.patch_surface_status, status),
        ]:
            np.testing.assert_array_equal(got, want)
            assert got.dtype == want.dtype
            assert not got.flags.writeable
            assert got.base is recon

    def test_a_render_that_names_no_resolution_follows_the_surface(
        self, surfaced, seoul_bull_ground_truth_sfmr
    ):
        recon, _ = surfaced
        assert recon.default_bitmap_resolution == R
        plain = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        assert plain.default_bitmap_resolution == 24
        assert plain.patch_surface_status is None

    def test_the_three_are_passed_together_or_dropped(self, surfaced):
        recon, data = surfaced
        surface = _surface(data)
        for left_out in surface:
            given = {k: v for k, v in surface.items() if k != left_out}
            with pytest.raises(ValueError, match=f"without '{left_out}'"):
                recon.clone_with_changes(**given)
        for key in surface:
            with pytest.raises(ValueError, match="passed together"):
                recon.clone_with_changes(**{key: surface[key]})
        with pytest.raises(ValueError, match="'patch_surface_status' as None"):
            recon.clone_with_changes(**dict(surface, patch_surface_status=None))
        dropped = recon.clone_with_changes(**{k: None for k in surface})
        assert dropped.patch_height_codes_y_x is None
        assert dropped.patch_visibility_y_x_bits is None
        assert dropped.patch_surface_status is None

    def test_columns_the_format_refuses_are_refused(self, surfaced):
        recon, data = surfaced
        surface = _surface(data)
        bits = surface["patch_visibility_y_x_bits"].copy()
        # Texel (0, 0) of every measured point is excluded.
        bits[:, 0] |= 1
        with pytest.raises(ValueError, match="an excluded texel's bit is 0"):
            recon.clone_with_changes(**dict(surface, patch_visibility_y_x_bits=bits))
        with pytest.raises(ValueError, match="shape"):
            recon.clone_with_changes(
                **dict(
                    surface,
                    patch_height_codes_y_x=surface["patch_height_codes_y_x"][:-1],
                )
            )
        status = surface["patch_surface_status"]
        with pytest.raises(ValueError, match="patch_surface_status"):
            recon.clone_with_changes(**dict(surface, patch_surface_status=status[:-1]))
        with pytest.raises(TypeError, match="patch_surface_status"):
            recon.clone_with_changes(
                **dict(surface, patch_surface_status=status.astype(np.int64))
            )
        two = status.copy()
        two[0] = 2
        with pytest.raises(ValueError, match="point 0 is 2, not 0 .unmeasured. or 1"):
            recon.clone_with_changes(**dict(surface, patch_surface_status=two))
        # A measured point marked unmeasured keeps rows that are not the
        # default.
        p = int(np.flatnonzero(status == 1)[0])
        lost = status.copy()
        lost[p] = 0
        with pytest.raises(ValueError, match=f"point {p} is unmeasured and holds"):
            recon.clone_with_changes(**dict(surface, patch_surface_status=lost))
        # A point with no patch surface marked measured.
        has = points_with_a_patch_surface(data)
        if not has.all():
            q = int(np.flatnonzero(~has)[0])
            wrong = status.copy()
            wrong[q] = 1
            with pytest.raises(ValueError, match=f"point {q} is measured"):
                recon.clone_with_changes(**dict(surface, patch_surface_status=wrong))


class TestEditsCarryTheStatus:
    def test_a_moved_point_is_kept_resampled_or_left_unmeasured(self, surfaced):
        """Moved along its normal: kept, since heights are measured from the
        centre. Moved one texel along ``u``: resampled, and still measured.
        Moved ten half-extents along ``u``: unmeasured. An unmeasured point
        moved one texel stays unmeasured. Every other point keeps its rows and
        status."""
        recon, data = surfaced
        normal, half_extent, u_axis = _frames(data)
        status = recon.patch_surface_status
        finite = recon.positions_xyzw[:, 3] != 0.0
        measured = np.flatnonzero(finite & (status == 1))
        unmeasured = np.flatnonzero(
            finite & (status == 0) & points_with_a_patch_surface(data)
        )
        lifted, slid, far = measured[0::4], measured[1::4], measured[2::4]
        still_flat = unmeasured[0::2]
        xyzw = recon.positions_xyzw.copy()
        xyzw[lifted, :3] += 0.5 * (half_extent[lifted, None] * normal[lifted])
        for moved in (slid, still_flat):
            xyzw[moved, :3] += (2.0 / R) * half_extent[moved, None] * u_axis[moved]
        xyzw[far, :3] += 10.0 * half_extent[far, None] * u_axis[far]
        out = recon.clone_with_changes(positions=xyzw)
        default_heights, default_bits = _default_rows(out, data)
        moved = np.zeros(recon.point_count, dtype=bool)
        moved[np.concatenate([slid, far])] = True
        np.testing.assert_array_equal(
            out.patch_height_codes_y_x[~moved], recon.patch_height_codes_y_x[~moved]
        )
        obs_kept = ~moved[out.track_point_indexes]
        np.testing.assert_array_equal(
            out.patch_visibility_y_x_bits[obs_kept],
            recon.patch_visibility_y_x_bits[obs_kept],
        )
        np.testing.assert_array_equal(
            out.patch_height_codes_y_x[far], default_heights[far]
        )
        obs_far = np.isin(out.track_point_indexes, far)
        np.testing.assert_array_equal(
            out.patch_visibility_y_x_bits[obs_far], default_bits[obs_far]
        )
        expected_status = status.copy()
        expected_status[far] = 0
        np.testing.assert_array_equal(out.patch_surface_status, expected_status)
        assert (out.patch_surface_status[slid] == 1).all()
        assert (out.patch_surface_status[still_flat] == 0).all() and len(still_flat)
        np.testing.assert_array_equal(
            out.patch_height_codes_y_x[still_flat], default_heights[still_flat]
        )
        for p in slid:
            got = out.patch_height_codes_y_x[p]
            assert not np.array_equal(got, recon.patch_height_codes_y_x[p]), p
            assert not np.array_equal(got, default_heights[p]), p
            # The old column 0 has slid off the square's edge: column R - 1
            # lies past the old square and is excluded.
            assert (got[:, R - 1] == -128).all(), p

    def test_replaced_tracks_keep_each_observation_s_bits(self, surfaced):
        recon, _ = surfaced
        keep = np.arange(recon.observation_count) % 4 != 1
        out = recon.clone_with_changes(
            track_image_indexes=recon.track_image_indexes[keep],
            # An embedded_patches value has no feature indexes to carry.
            track_feature_indexes=np.zeros(int(keep.sum()), dtype=np.uint32),
            track_point_indexes=recon.track_point_indexes[keep],
            keypoints_xy=recon.keypoints_xy[keep],
            reference_observations=np.full(recon.point_count, -1, dtype=np.int32),
        )
        np.testing.assert_array_equal(
            out.patch_height_codes_y_x, recon.patch_height_codes_y_x
        )
        np.testing.assert_array_equal(
            out.patch_surface_status, recon.patch_surface_status
        )
        np.testing.assert_array_equal(
            out.patch_visibility_y_x_bits, recon.patch_visibility_y_x_bits[keep]
        )

    def test_a_point_mask_keeps_every_row_and_status(self, surfaced):
        recon, _ = surfaced
        mask = np.arange(recon.point_count) % 3 != 0
        filtered = recon.filter_points_by_mask(mask)
        np.testing.assert_array_equal(
            filtered.patch_height_codes_y_x, recon.patch_height_codes_y_x[mask]
        )
        np.testing.assert_array_equal(
            filtered.patch_surface_status, recon.patch_surface_status[mask]
        )
        np.testing.assert_array_equal(
            filtered.patch_visibility_y_x_bits,
            recon.patch_visibility_y_x_bits[mask[recon.track_point_indexes]],
        )

    def test_dropping_the_patch_frames_drops_the_surface(self, surfaced):
        recon, _ = surfaced
        out = recon.clone_with_changes(patches=None)
        assert out.patch_height_codes_y_x is None
        assert out.patch_surface_status is None

    def test_a_value_without_a_surface_gains_none(self, seoul_bull_ground_truth_sfmr):
        recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        xyzw = recon.positions_xyzw.copy()
        xyzw[:, :3] += 0.01
        out = recon.clone_with_changes(positions=xyzw)
        assert out.patch_height_codes_y_x is None
        assert out.patch_surface_status is None


class TestPointRecords:
    def test_a_record_carries_its_rows_and_status_through_an_edit(self, surfaced):
        recon, _ = surfaced
        edited = EditedReconstruction(recon)
        status = recon.patch_surface_status
        measured = np.flatnonzero((recon.positions_xyzw[:, 3] != 0.0) & (status == 1))
        p, q = int(measured[0]), int(measured[1])
        record = edited.point(p)
        np.testing.assert_array_equal(
            record["patch_height_codes_y_x"], recon.patch_height_codes_y_x[p]
        )
        assert record["patch_surface_status"] == 1
        rows = recon.track_point_indexes == p
        np.testing.assert_array_equal(
            record["patch_visibility_y_x_bits"], recon.patch_visibility_y_x_bits[rows]
        )

        # The same record back keeps the rows. A record moved off its patch
        # that drops the three keys, as a caller that changes the frame does,
        # is unmeasured; one that states rows for its new frame stores them,
        # measured.
        kept = edited.replace_point(p, record)
        moved = dict(edited.point(q))
        u = np.asarray(moved["patch_u_halfvec"], dtype=np.float64)
        moved["position"] = np.asarray(moved["position"]) + 10.0 * u
        stated = dict(moved)
        for key in (
            "patch_height_codes_y_x",
            "patch_visibility_y_x_bits",
            "patch_surface_status",
        ):
            del moved[key]
        lost = edited.replace_point(q, moved)
        np.testing.assert_array_equal(
            edited.point(kept)["patch_height_codes_y_x"],
            recon.patch_height_codes_y_x[p],
        )
        np.testing.assert_array_equal(
            edited.point(lost)["patch_height_codes_y_x"], np.zeros((R, R), np.int8)
        )
        assert (edited.point(lost)["patch_visibility_y_x_bits"] == 0xFF).all()
        assert edited.point(lost)["patch_surface_status"] == 0
        stated["patch_height_codes_y_x"] = np.full((R, R), 3, np.int8)
        stated["patch_visibility_y_x_bits"] = np.full_like(
            stated["patch_visibility_y_x_bits"], 0xFF
        )
        del stated["patch_surface_status"]
        at = edited.replace_point(lost, stated)
        np.testing.assert_array_equal(
            edited.point(at)["patch_height_codes_y_x"], np.full((R, R), 3, np.int8)
        )
        assert edited.point(at)["patch_surface_status"] == 1

    def test_a_status_stated_without_rows_is_stored_or_refused(self, surfaced):
        """``patch_surface_status=0`` with no rows forgets a measured patch;
        ``1`` with no rows is kept where the rule keeps the patch and refused
        where the rule would leave it unmeasured, as for a far move or a new
        point; no status leaves it to the rule."""
        recon, _ = surfaced
        edited = EditedReconstruction(recon)
        status = recon.patch_surface_status
        measured = np.flatnonzero((recon.positions_xyzw[:, 3] != 0.0) & (status == 1))
        p, q, r = (int(i) for i in measured[:3])

        def without_rows(i, **changes):
            record = dict(edited.point(i))
            del record["patch_height_codes_y_x"], record["patch_visibility_y_x_bits"]
            record.update(changes)
            return record

        at = edited.replace_point(p, without_rows(p, patch_surface_status=0))
        assert edited.point(at)["patch_surface_status"] == 0
        assert not edited.point(at)["patch_height_codes_y_x"].any()
        assert (edited.point(at)["patch_visibility_y_x_bits"] == 0xFF).all()

        record = without_rows(q, patch_surface_status=1)
        u = np.asarray(record["patch_u_halfvec"], dtype=np.float64)
        record["position"] = np.asarray(record["position"]) + 10.0 * u
        with pytest.raises(ValueError, match="cannot be carried"):
            edited.replace_point(q, record)
        del record["patch_surface_status"]
        at = edited.replace_point(q, record)
        assert edited.point(at)["patch_surface_status"] == 0

        at = edited.replace_point(r, without_rows(r, patch_surface_status=1))
        assert edited.point(at)["patch_surface_status"] == 1
        np.testing.assert_array_equal(
            edited.point(at)["patch_height_codes_y_x"], recon.patch_height_codes_y_x[r]
        )
        with pytest.raises(ValueError, match="the point is new"):
            edited.add_point(without_rows(at, patch_surface_status=1))

    def test_a_record_s_status_is_checked(self, surfaced):
        recon, _ = surfaced
        edited = EditedReconstruction(recon)
        status = recon.patch_surface_status
        p = int(np.flatnonzero((recon.positions_xyzw[:, 3] != 0.0) & (status == 1))[0])
        record = dict(edited.point(p))
        with pytest.raises(ValueError, match="'patch_surface_status'.*2 is not"):
            edited.replace_point(p, dict(record, patch_surface_status=2))
        with pytest.raises(ValueError, match="is unmeasured and holds"):
            edited.replace_point(p, dict(record, patch_surface_status=0))
        flat = dict(
            record,
            patch_surface_status=0,
            patch_height_codes_y_x=np.zeros((R, R), np.int8),
            patch_visibility_y_x_bits=np.full_like(
                record["patch_visibility_y_x_bits"], 0xFF
            ),
        )
        at = edited.replace_point(p, flat)
        assert edited.point(at)["patch_surface_status"] == 0
        materialized = edited.materialize()[0]
        assert materialized.patch_surface_status[p] == 0


class TestSourcePointIndexes:
    def test_named_sources_keep_their_rows_in_their_new_places(self, surfaced):
        """With the point count unchanged and the tracks kept, naming each
        point's source as itself keeps every row and status; naming none
        leaves every patch unmeasured."""
        recon, data = surfaced
        n = recon.point_count
        same = recon.clone_with_changes(source_point_indexes=np.arange(n))
        np.testing.assert_array_equal(
            same.patch_height_codes_y_x, recon.patch_height_codes_y_x
        )
        np.testing.assert_array_equal(
            same.patch_surface_status, recon.patch_surface_status
        )
        none = recon.clone_with_changes(source_point_indexes=np.full(n, -1))
        heights, bits = _default_rows(recon, data)
        np.testing.assert_array_equal(none.patch_height_codes_y_x, heights)
        np.testing.assert_array_equal(none.patch_visibility_y_x_bits, bits)
        assert not none.patch_surface_status.any()

    def test_a_bad_source_is_refused(self, surfaced):
        recon, _ = surfaced
        n = recon.point_count
        with pytest.raises(ValueError, match="one per point"):
            recon.clone_with_changes(source_point_indexes=np.arange(n - 1))
        with pytest.raises(ValueError, match="neither -1 nor"):
            recon.clone_with_changes(source_point_indexes=np.full(n, n))

    def test_a_bad_source_is_refused_without_a_surface(
        self, seoul_bull_ground_truth_sfmr
    ):
        recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        n = recon.point_count
        with pytest.raises(ValueError, match="one per point"):
            recon.clone_with_changes(source_point_indexes=np.arange(n)[:3])
        with pytest.raises(ValueError, match="neither -1 nor"):
            recon.clone_with_changes(source_point_indexes=np.full(n, -2))


class TestCommands:
    @pytest.mark.parametrize(
        "args",
        [
            ["--bundle-adjust"],
            # The grown plane, which measures no surface, so nothing becomes
            # measured.
            ["--refine-normals", "method=grown_plane"],
            ["--filter-by-reprojection-error", "0.5"],
            ["--scale", "2.5"],
        ],
        ids=["bundle_adjust", "refine_normals", "filter", "scale"],
    )
    def test_a_file_of_measured_and_unmeasured_points_survives_a_command(
        self, seoul_bull_ground_truth_sfmr, args
    ):
        """Every eighth point of the ground truth with a patch surface of
        measured and unmeasured points, through a command that moves points or
        drops them: the output verifies, every unmeasured point stays
        unmeasured with the default rows, and a similarity keeps every row and
        status."""
        from click.testing import CliRunner

        from sfmtool.cli import main
        from sfmtool.fileio import verify_sfmr
        from tests.conftest import SEOUL_BULL_POINT_STEP, every_nth_point

        path = seoul_bull_ground_truth_sfmr.with_name("mixed.sfmr")
        subset = every_nth_point(
            SfmrReconstruction.load(seoul_bull_ground_truth_sfmr),
            SEOUL_BULL_POINT_STEP,
        )
        subset.save(str(path), operation="test subset")
        data = read_sfmr(path)
        surface = _surface(data)
        SfmrReconstruction.load(path).clone_with_changes(**surface).save(
            str(path), operation="test surface"
        )
        recon = SfmrReconstruction.load(path)
        assert (recon.patch_surface_status == 0).any()
        assert (recon.patch_surface_status == 1).any()

        out_path = path.with_name("out.sfmr")
        result = CliRunner().invoke(main, ["xform", str(path), str(out_path), *args])
        assert result.exit_code == 0, result.output
        assert verify_sfmr(out_path) == (True, [])
        out = SfmrReconstruction.load(out_path)
        # Each output point's source, by its position where the command left
        # positions alone and by its index where it keeps every point.
        if args[0] == "--filter-by-reprojection-error":
            assert out.point_count < recon.point_count
            sources = [
                int(np.flatnonzero((recon.positions_xyzw == xyzw).all(axis=1))[0])
                for xyzw in out.positions_xyzw
            ]
        else:
            assert out.point_count == recon.point_count
            sources = list(range(out.point_count))
        before = recon.patch_surface_status[sources]
        after = out.patch_surface_status
        # Nothing becomes measured, and an unmeasured point holds the default
        # rows.
        assert not (after > before).any()
        heights, bits = _default_rows(out, read_sfmr(out_path))
        unmeasured = after == 0
        np.testing.assert_array_equal(
            out.patch_height_codes_y_x[unmeasured], heights[unmeasured]
        )
        obs = unmeasured[out.track_point_indexes]
        np.testing.assert_array_equal(out.patch_visibility_y_x_bits[obs], bits[obs])
        # The bundle adjustment of the subset moves its points by many
        # half-extents, off their patches, so it may leave none measured.
        if args[0] != "--bundle-adjust":
            assert after.any(), "some measured patch is carried"
        if args[0] in ("--scale", "--filter-by-reprojection-error"):
            np.testing.assert_array_equal(after, before)
            np.testing.assert_array_equal(
                out.patch_height_codes_y_x, recon.patch_height_codes_y_x[sources]
            )


class TestConversion:
    """``to_patch_surfaces`` and ``drop_patch_surfaces``: the mode a
    reconstruction is converted into and out of."""

    def test_to_patch_surfaces_gives_every_point_the_default_rows(
        self, seoul_bull_ground_truth_sfmr
    ):
        recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        assert recon.patch_surface_status is None
        assert recon.patch_bitmap_resolution is None
        events = []
        out = recon.to_patch_surfaces(progress=Progress(on_event=events.append))
        assert recon.patch_surface_status is None, "the input is unchanged"
        # Its two phases, the first counting every point, in order.
        entered = [e.phase for e in events if isinstance(e, Event.Enter)]
        assert entered == ["patch frames", "rows"]
        done = [e.done for e in events if isinstance(e, Event.Count)]
        assert done == sorted(set(done)) and done[-1] == recon.point_count
        # No stored bitmaps, so the render's default resolution.
        assert out.patch_surface_resolution == 24
        np.testing.assert_array_equal(
            out.patch_surface_status, np.zeros(recon.point_count, dtype=np.uint8)
        )
        np.testing.assert_array_equal(
            out.patch_height_codes_y_x,
            np.zeros((recon.point_count, 24, 24), dtype=np.int8),
        )
        # 576 texels fill 72 bytes exactly: every bit `1` for a point with a
        # patch surface, at infinity too, and `0` for one with none.
        has = points_with_a_patch_surface(read_sfmr(seoul_bull_ground_truth_sfmr))
        assert has.any()
        at_infinity = np.asarray(recon.point_is_at_infinity, dtype=bool)
        assert (has & at_infinity).any()
        bits = np.zeros((recon.observation_count, 72), dtype=np.uint8)
        bits[has[recon.track_point_indexes]] = 0xFF
        np.testing.assert_array_equal(out.patch_visibility_y_x_bits, bits)

    def test_the_conversions_refuse_and_round_trip(
        self, seoul_bull_ground_truth_sfmr, seoul_bull_workspace_once
    ):
        recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        with pytest.raises(ValueError, match="holds no patch surfaces"):
            recon.drop_patch_surfaces()
        surfaces = recon.to_patch_surfaces()
        with pytest.raises(ValueError, match="already holds patch surfaces"):
            surfaces.to_patch_surfaces()
        back, how = surfaces.drop_patch_surfaces()
        assert how == "nothing_else"
        assert back.patch_surface_status is None
        assert back.patch_height_codes_y_x is None
        assert back.patch_visibility_y_x_bits is None
        for name in ("positions_xyzw", "normals", "track_point_indexes"):
            np.testing.assert_array_equal(getattr(back, name), getattr(recon, name))
        assert back.patches is not None, "the patch frames stay"
        # A sift_files reconstruction with no patch frames names the step
        # that embeds its patches.
        sift = SfmrReconstruction.load(seoul_bull_workspace_once)
        with pytest.raises(ValueError, match="--to-embedded-patches"):
            sift.to_patch_surfaces()
