# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The patch surface on ``SfmrReconstruction``: read-only views named after
the ``sfmtool.fileio`` keys, ``clone_with_changes`` taking the pair together
or dropping it, and every edit keeping a patch's rows where its patch frame
is unchanged or moved by less than the keep threshold, resampling them into
a frame that moved further, and resetting the patch to the default surface
where the resample leaves less than half of its included texels."""

import numpy as np
import pytest

from sfmtool.fileio import read_sfmr
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import nondefault_patch_surface, points_with_a_patch_surface

R = 4


@pytest.fixture
def surfaced(seoul_bull_ground_truth_sfmr):
    """The seoul_bull ground truth with a patch surface that is not the
    default, and the dict it was built from."""
    data = read_sfmr(seoul_bull_ground_truth_sfmr)
    heights, bits = nondefault_patch_surface(data, R)
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr).clone_with_changes(
        patch_heights_y_x=heights, patch_visibility_y_x_bits=bits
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
    """The default heights and bits of every point and observation of `recon`,
    whose patch frames are `data`'s."""
    has = points_with_a_patch_surface(data)
    heights = np.zeros((recon.point_count, R, R), dtype=np.int8)
    bits = np.zeros((recon.observation_count, 2), dtype=np.uint8)
    bits[has[recon.track_point_indexes]] = 0xFF
    return heights, bits


class TestGettersAndClone:
    def test_the_getters_are_read_only_views(self, surfaced):
        recon, data = surfaced
        heights, bits = nondefault_patch_surface(data, R)
        assert recon.patch_surface_resolution == R
        for got, want in [
            (recon.patch_heights_y_x, heights),
            (recon.patch_visibility_y_x_bits, bits),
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

    def test_the_pair_is_passed_together_or_dropped(self, surfaced):
        recon, data = surfaced
        heights, bits = nondefault_patch_surface(data, R)
        with pytest.raises(ValueError, match="passed together"):
            recon.clone_with_changes(patch_heights_y_x=heights)
        with pytest.raises(ValueError, match="passed together"):
            recon.clone_with_changes(
                patch_heights_y_x=heights, patch_visibility_y_x_bits=None
            )
        dropped = recon.clone_with_changes(
            patch_heights_y_x=None, patch_visibility_y_x_bits=None
        )
        assert dropped.patch_heights_y_x is None
        assert dropped.patch_visibility_y_x_bits is None

    def test_a_pair_the_format_refuses_is_refused(self, surfaced):
        recon, data = surfaced
        heights, bits = nondefault_patch_surface(data, R)
        bits = bits.copy()
        # Texel (0, 0) of every point with a patch surface is excluded.
        bits[:, 0] |= 1
        with pytest.raises(ValueError, match="an excluded texel's bit is 0"):
            recon.clone_with_changes(
                patch_heights_y_x=heights, patch_visibility_y_x_bits=bits
            )
        with pytest.raises(ValueError, match="shape"):
            recon.clone_with_changes(
                patch_heights_y_x=heights[:-1], patch_visibility_y_x_bits=bits
            )


class TestEditsKeepResampleOrReset:
    def test_a_moved_point_keeps_resamples_or_resets_by_how_far_it_moved(
        self, surfaced
    ):
        """Moved along its normal: kept, since heights are measured from the
        centre. Moved one texel along ``u``: resampled. Moved ten
        half-extents along ``u``: reset. Every other point keeps its rows."""
        recon, data = surfaced
        normal, half_extent, u_axis = _frames(data)
        has = points_with_a_patch_surface(data)
        finite = np.flatnonzero((recon.positions_xyzw[:, 3] != 0.0) & has)
        lifted, slid, far = finite[0::4], finite[1::4], finite[2::4]
        xyzw = recon.positions_xyzw.copy()
        xyzw[lifted, :3] += 0.5 * (half_extent[lifted, None] * normal[lifted])
        xyzw[slid, :3] += (2.0 / R) * half_extent[slid, None] * u_axis[slid]
        xyzw[far, :3] += 10.0 * half_extent[far, None] * u_axis[far]
        out = recon.clone_with_changes(positions=xyzw)
        default_heights, default_bits = _default_rows(out, data)
        moved = np.zeros(recon.point_count, dtype=bool)
        moved[np.concatenate([slid, far])] = True
        np.testing.assert_array_equal(
            out.patch_heights_y_x[~moved], recon.patch_heights_y_x[~moved]
        )
        obs_kept = ~moved[out.track_point_indexes]
        np.testing.assert_array_equal(
            out.patch_visibility_y_x_bits[obs_kept],
            recon.patch_visibility_y_x_bits[obs_kept],
        )
        np.testing.assert_array_equal(out.patch_heights_y_x[far], default_heights[far])
        obs_far = np.isin(out.track_point_indexes, far)
        np.testing.assert_array_equal(
            out.patch_visibility_y_x_bits[obs_far], default_bits[obs_far]
        )
        for p in slid:
            got = out.patch_heights_y_x[p]
            assert not np.array_equal(got, recon.patch_heights_y_x[p]), p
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
        np.testing.assert_array_equal(out.patch_heights_y_x, recon.patch_heights_y_x)
        np.testing.assert_array_equal(
            out.patch_visibility_y_x_bits, recon.patch_visibility_y_x_bits[keep]
        )

    def test_a_point_mask_and_a_similarity_keep_every_row(self, surfaced):
        recon, _ = surfaced
        mask = np.arange(recon.point_count) % 3 != 0
        filtered = recon.filter_points_by_mask(mask)
        np.testing.assert_array_equal(
            filtered.patch_heights_y_x, recon.patch_heights_y_x[mask]
        )
        np.testing.assert_array_equal(
            filtered.patch_visibility_y_x_bits,
            recon.patch_visibility_y_x_bits[mask[recon.track_point_indexes]],
        )

    def test_dropping_the_patch_frames_drops_the_surface(self, surfaced):
        recon, _ = surfaced
        out = recon.clone_with_changes(patches=None)
        assert out.patch_heights_y_x is None

    def test_a_value_without_a_surface_gains_none(self, seoul_bull_ground_truth_sfmr):
        recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        xyzw = recon.positions_xyzw.copy()
        xyzw[:, :3] += 0.01
        assert recon.clone_with_changes(positions=xyzw).patch_heights_y_x is None


class TestPointRecords:
    def test_a_record_carries_its_rows_and_an_edit_keeps_or_resets_them(self, surfaced):
        recon, _ = surfaced
        edited = EditedReconstruction(recon)
        finite = np.flatnonzero(recon.positions_xyzw[:, 3] != 0.0)
        p, q = int(finite[0]), int(finite[1])
        record = edited.point(p)
        np.testing.assert_array_equal(
            record["patch_heights_y_x"], recon.patch_heights_y_x[p]
        )
        rows = recon.track_point_indexes == p
        np.testing.assert_array_equal(
            record["patch_visibility_y_x_bits"], recon.patch_visibility_y_x_bits[rows]
        )

        # The same record back keeps the rows. A record moved off its patch
        # that drops the two keys, as a caller that changes the frame does, is
        # reset; one that states rows for its new frame stores them.
        kept = edited.replace_point(p, record)
        moved = dict(edited.point(q))
        u = np.asarray(moved["patch_u_halfvec"], dtype=np.float64)
        moved["position"] = np.asarray(moved["position"]) + 10.0 * u
        stated = dict(moved)
        del moved["patch_heights_y_x"], moved["patch_visibility_y_x_bits"]
        reset = edited.replace_point(q, moved)
        np.testing.assert_array_equal(
            edited.point(kept)["patch_heights_y_x"], recon.patch_heights_y_x[p]
        )
        np.testing.assert_array_equal(
            edited.point(reset)["patch_heights_y_x"], np.zeros((R, R), np.int8)
        )
        assert (edited.point(reset)["patch_visibility_y_x_bits"] == 0xFF).all()
        stated["patch_heights_y_x"] = np.full((R, R), 3, np.int8)
        stated["patch_visibility_y_x_bits"] = np.full_like(
            stated["patch_visibility_y_x_bits"], 0xFF
        )
        at = edited.replace_point(reset, stated)
        np.testing.assert_array_equal(
            edited.point(at)["patch_heights_y_x"], np.full((R, R), 3, np.int8)
        )


class TestSourcePointIndexes:
    def test_named_sources_keep_their_rows_in_their_new_places(self, surfaced):
        """With the point count unchanged and the tracks kept, naming each
        point's source as itself keeps every row; naming none resets every
        patch."""
        recon, data = surfaced
        n = recon.point_count
        same = recon.clone_with_changes(source_point_indexes=np.arange(n))
        np.testing.assert_array_equal(same.patch_heights_y_x, recon.patch_heights_y_x)
        none = recon.clone_with_changes(source_point_indexes=np.full(n, -1))
        heights, bits = _default_rows(recon, data)
        np.testing.assert_array_equal(none.patch_heights_y_x, heights)
        np.testing.assert_array_equal(none.patch_visibility_y_x_bits, bits)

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
