# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The patch surface on ``SfmrReconstruction``: read-only views named after
the ``sfmtool.fileio`` keys, ``clone_with_changes`` taking the pair together
or dropping it, and every edit keeping a patch's rows where its patch frame
is unchanged and resetting it to the default surface where it is not."""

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


class TestEditsKeepOrReset:
    def test_a_moved_point_is_reset_and_the_rest_keep_their_rows(self, surfaced):
        recon, data = surfaced
        xyzw = recon.positions_xyzw.copy()
        moved = np.flatnonzero(xyzw[:, 3] != 0.0)[::3]
        xyzw[moved, :3] += 0.01
        out = recon.clone_with_changes(positions=xyzw)
        default_heights, default_bits = _default_rows(out, data)
        moved_mask = np.zeros(recon.point_count, dtype=bool)
        moved_mask[moved] = True
        obs_moved = moved_mask[out.track_point_indexes]
        np.testing.assert_array_equal(
            out.patch_heights_y_x[moved_mask], default_heights[moved_mask]
        )
        np.testing.assert_array_equal(
            out.patch_heights_y_x[~moved_mask], recon.patch_heights_y_x[~moved_mask]
        )
        np.testing.assert_array_equal(
            out.patch_visibility_y_x_bits[obs_moved], default_bits[obs_moved]
        )
        np.testing.assert_array_equal(
            out.patch_visibility_y_x_bits[~obs_moved],
            recon.patch_visibility_y_x_bits[~obs_moved],
        )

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

        # The same record back keeps the rows. A moved record that drops the
        # two keys, as a caller that changes the frame does, is reset; one that
        # states rows for its new frame stores them.
        kept = edited.replace_point(p, record)
        moved = dict(edited.point(q))
        moved["position"] = np.asarray(moved["position"]) + 0.01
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
