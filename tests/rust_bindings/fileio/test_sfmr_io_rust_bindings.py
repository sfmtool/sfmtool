# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``.sfmr`` dict I/O bindings (``read_sfmr`` / ``write_sfmr``).

The dict API is columnar: ``read_sfmr`` hands back every stored array and
``write_sfmr`` puts them back, so ``write_sfmr(out, read_sfmr(path))`` must
reproduce the file's columns for either observation source — including an
``embedded_patches`` one, whose write validation demands the per-point patch
frame.
"""

import json
import zipfile
from compression import zstd
from pathlib import Path

import numpy as np
import pytest

from sfmtool.fileio import (
    LENGTH_UNIT_NAMES,
    POINT_CONSTRAINT_NAMES,
    read_sfmr,
    read_sfmr_content_hash,
    read_sfmr_metadata,
    verify_sfmr,
    write_sfmr,
)
from sfmtool.patches import PatchCloud
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import (
    SEOUL_BULL_DIR,
    SEOUL_BULL_GROUND_TRUTH,
    points_with_a_patch_surface,
    without_odd_finite_frames,
)

# Every numpy-array key `read_sfmr` emits. Optional columns are `None` when the
# file does not carry them.
ARRAY_KEYS = (
    "camera_indexes",
    "quaternions_wxyz",
    "translations_xyz",
    "thumbnails_y_x_rgb",
    "positions_xyzw",
    "colors_rgb",
    "reprojection_errors",
    "normals_xyz",
    "normal_confidence",
    "point_constraints",
    "constraint_distances",
    "constraint_reference_images",
    "patch_u_halfvec_xyz",
    "patch_v_halfvec_xyz",
    "patch_bitmaps_y_x_rgba",
    "patch_height_codes_y_x",
    "patch_visibility_y_x_bits",
    "patch_surface_status",
    "image_indexes",
    "feature_indexes",
    "keypoints_xy",
    "observation_confidence",
    "point_indexes",
    "observation_counts",
    "reference_observations",
    "observed_depth_histogram_counts",
)


def _assert_columns_identical(lhs: dict, rhs: dict) -> None:
    """Every array column matches bit for bit (and absence matches absence)."""
    for key in ARRAY_KEYS:
        assert key in lhs, key
        assert key in rhs, key
        a, b = lhs[key], rhs[key]
        if a is None or b is None:
            assert a is None and b is None, f"{key}: {a!r} vs {b!r}"
            continue
        assert a.dtype == b.dtype, key
        assert a.shape == b.shape, key
        # Bitwise, so a float column that merely round-trips to within an ulp
        # still fails.
        assert a.tobytes() == b.tobytes(), key


def _embedded_patches_sfmr(recon: SfmrReconstruction, path):
    """Write `recon` (a ``sift_files`` one) out as an ``embedded_patches`` file.

    Carries a per-point patch frame and bitmaps plus both confidence columns,
    with per-row-distinct values so a dropped, zeroed or reordered column is
    visible.
    """
    n_obs = int(np.asarray(recon.track_image_indexes).shape[0])
    n_img = len(recon.image_names)
    n_pts = recon.point_count

    # Keypoints must sit inside the image bounds for read/verify to accept them.
    keypoints = np.arange(n_obs * 2, dtype=np.float32).reshape(n_obs, 2)
    keypoints[:, 0] %= min(c.width for c in recon.cameras)
    keypoints[:, 1] %= min(c.height for c in recon.cameras)

    half = (0.1 + 0.001 * np.arange(n_pts)).astype(np.float32)
    u = np.zeros((n_pts, 3), dtype=np.float32)
    v = np.zeros((n_pts, 3), dtype=np.float32)
    u[:, 0] = half
    v[:, 1] = half
    cloud = PatchCloud.from_halfvec_arrays(
        u, v, np.asarray(recon.positions_xyzw, dtype=np.float64)
    )

    resolution = 4
    bitmaps = (np.arange(n_pts * resolution * resolution * 4) % 251).astype(np.uint8)
    bitmaps = bitmaps.reshape(n_pts, resolution, resolution, 4)

    embedded = recon.clone_with_changes(
        feature_source="embedded_patches",
        keypoints_xy=keypoints,
        image_file_hashes=[bytes([i % 256] * 16) for i in range(n_img)],
        patches=cloud,
        patch_bitmaps=bitmaps,
        normal_confidence=(np.arange(n_pts) % 255 + 1).astype(np.uint8),
        observation_confidence=(np.arange(n_obs) % 255 + 1).astype(np.uint8),
    )
    embedded.save(path)
    return path


@pytest.fixture
def embedded_patches_sfmr(seoul_bull_sfmr_only, tmp_path):
    recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
    return _embedded_patches_sfmr(recon, tmp_path / "embedded.sfmr")


class TestDictRoundTrip:
    def test_embedded_patches_columns_survive(self, embedded_patches_sfmr, tmp_path):
        data = read_sfmr(embedded_patches_sfmr)

        # The patch frame is what an embedded_patches file is required to carry.
        n_pts = data["positions_xyzw"].shape[0]
        for key in ("patch_u_halfvec_xyz", "patch_v_halfvec_xyz"):
            assert data[key].dtype == np.float32, key
            assert data[key].shape == (n_pts, 3), key
        bitmaps = data["patch_bitmaps_y_x_rgba"]
        assert bitmaps.dtype == np.uint8
        assert bitmaps.shape == (n_pts, 4, 4, 4)
        # Its sift_files counterparts stay absent.
        assert data["feature_indexes"] is None
        assert data["keypoints_xy"] is not None
        # The two confidence columns are optional and independent of the patch
        # frame, and are read back the same way.
        assert data["normal_confidence"].shape == (n_pts,)
        assert data["observation_confidence"].shape == (data["keypoints_xy"].shape[0],)

        out = tmp_path / "roundtrip.sfmr"
        write_sfmr(out, data, skip_recompute_depth_stats=True)
        _assert_columns_identical(data, read_sfmr(out))

    def test_edited_embedded_patches_writes(self, embedded_patches_sfmr, tmp_path):
        """The reported failure: read, edit, write with the default recompute."""
        data = read_sfmr(embedded_patches_sfmr)
        colors = data["colors_rgb"].copy()
        colors[:, 0] = 7
        data["colors_rgb"] = colors

        out = tmp_path / "edited.sfmr"
        write_sfmr(out, data)

        reloaded = read_sfmr(out)
        assert reloaded["metadata"]["feature_source"] == "embedded_patches"
        np.testing.assert_array_equal(reloaded["colors_rgb"], colors)
        for key in (
            "patch_u_halfvec_xyz",
            "patch_v_halfvec_xyz",
            "patch_bitmaps_y_x_rgba",
            "keypoints_xy",
        ):
            assert reloaded[key].tobytes() == data[key].tobytes(), key

    def test_sift_files_columns_survive(self, seoul_bull_sfmr_only, tmp_path):
        data = read_sfmr(seoul_bull_sfmr_only)
        assert data["metadata"]["feature_source"] == "sift_files"
        # A sift_files file carries no patch frame; the keys are present as None.
        for key in (
            "patch_u_halfvec_xyz",
            "patch_v_halfvec_xyz",
            "patch_bitmaps_y_x_rgba",
        ):
            assert data[key] is None, key
        assert data["feature_indexes"] is not None

        out = tmp_path / "roundtrip.sfmr"
        write_sfmr(out, data, skip_recompute_depth_stats=True)
        _assert_columns_identical(data, read_sfmr(out))

    def test_patch_frame_can_be_dropped_by_key(self, embedded_patches_sfmr, tmp_path):
        """An explicit ``None`` clears a column — and the format then refuses the
        embedded_patches file that requires it."""
        data = read_sfmr(embedded_patches_sfmr)
        data["patch_u_halfvec_xyz"] = None
        data["patch_v_halfvec_xyz"] = None
        data["patch_bitmaps_y_x_rgba"] = None

        with pytest.raises(ValueError, match="requires patch_u_halfvec_xyz"):
            write_sfmr(tmp_path / "dropped.sfmr", data, skip_recompute_depth_stats=True)


class TestReferenceObservations:
    """``tracks/reference_observations``: per point, the observation whose
    render the bitmap is, within the point's own track, ``-1`` for none;
    present exactly with the patch frame."""

    def test_a_new_frame_names_no_reference_and_a_sift_file_has_no_column(
        self, embedded_patches_sfmr, seoul_bull_sfmr_only
    ):
        data = read_sfmr(embedded_patches_sfmr)
        refs = data["reference_observations"]
        assert refs.dtype == np.int32
        assert refs.shape == (data["positions_xyzw"].shape[0],)
        assert np.all(refs == -1)
        assert read_sfmr(seoul_bull_sfmr_only)["reference_observations"] is None
        assert (
            SfmrReconstruction.load(seoul_bull_sfmr_only).reference_observations is None
        )

    def test_a_column_set_by_clone_round_trips(self, embedded_patches_sfmr, tmp_path):
        recon = SfmrReconstruction.load(embedded_patches_sfmr)
        counts = np.asarray(recon.observation_counts).astype(np.int64)
        refs = (np.arange(len(counts)) % counts).astype(np.int32)
        refs[::3] = -1
        changed = recon.clone_with_changes(reference_observations=refs)
        np.testing.assert_array_equal(changed.reference_observations, refs)
        out = tmp_path / "refs.sfmr"
        changed.save(out)
        np.testing.assert_array_equal(read_sfmr(out)["reference_observations"], refs)
        assert verify_sfmr(out)[0]
        # Out of a point's track is refused.
        bad = refs.copy()
        bad[1] = counts[1]
        with pytest.raises(ValueError, match="reference observation"):
            recon.clone_with_changes(reference_observations=bad)

    def test_the_column_is_present_exactly_with_patch_frames(
        self, embedded_patches_sfmr, seoul_bull_sfmr_only
    ):
        # None on a value with patch frames, or a column on one without, is
        # refused rather than filled or dropped on save.
        framed = SfmrReconstruction.load(embedded_patches_sfmr)
        with pytest.raises(ValueError, match="pass -1"):
            framed.clone_with_changes(reference_observations=None)
        bare = SfmrReconstruction.load(seoul_bull_sfmr_only)
        refs = np.full(bare.point_count, -1, dtype=np.int32)
        with pytest.raises(ValueError, match="requires patch frames"):
            bare.clone_with_changes(reference_observations=refs)

    def test_replaced_tracks_move_each_reference_with_its_image(
        self, embedded_patches_sfmr
    ):
        recon = SfmrReconstruction.load(embedded_patches_sfmr)
        counts = np.asarray(recon.observation_counts).astype(np.int64)
        refs = np.where(counts > 1, counts - 1, -1).astype(np.int32)
        recon = recon.clone_with_changes(reference_observations=refs)
        pts = np.asarray(recon.track_point_indexes)
        imgs = np.asarray(recon.track_image_indexes)
        kxy = np.asarray(recon.keypoints_xy)
        # Drop each point's first observation.
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
        keep = np.ones(len(pts), dtype=bool)
        keep[offsets[counts > 2]] = False
        changed = recon.clone_with_changes(
            track_image_indexes=np.ascontiguousarray(imgs[keep]),
            track_feature_indexes=np.zeros(int(keep.sum()), dtype=np.uint32),
            track_point_indexes=np.ascontiguousarray(pts[keep]),
            keypoints_xy=np.ascontiguousarray(kxy[keep]),
            observation_confidence=np.ascontiguousarray(
                np.asarray(recon.observation_confidence)[keep]
            ),
        )
        new_refs = np.asarray(changed.reference_observations)
        new_counts = np.asarray(changed.observation_counts).astype(np.int64)
        new_offsets = np.concatenate([[0], np.cumsum(new_counts)[:-1]])
        new_imgs = np.asarray(changed.track_image_indexes)
        for p in range(len(counts)):
            if refs[p] < 0:
                assert new_refs[p] == -1
                continue
            image = imgs[offsets[p] + refs[p]]
            assert new_imgs[new_offsets[p] + new_refs[p]] == image
        # A point filter keeps each survivor's reference.
        fewer = changed.filter_points_by_mask(np.arange(len(counts)) % 2 == 0)
        np.testing.assert_array_equal(fewer.reference_observations, new_refs[::2])
        # A clone that changes the point count has no mapping from the old
        # points to the new, and every point names none. The tracks of the
        # point it drops go with it.
        positions = np.asarray(changed.positions_xyzw)[: len(counts) - 1]
        kept = changed.track_point_indexes < len(positions)
        confidence = changed.normal_confidence
        shorter = changed.clone_with_changes(
            positions=np.ascontiguousarray(positions),
            normal_confidence=None
            if confidence is None
            else np.ascontiguousarray(confidence[: len(positions)]),
            track_image_indexes=np.ascontiguousarray(new_imgs[kept]),
            track_feature_indexes=np.zeros(int(kept.sum()), dtype=np.uint32),
            track_point_indexes=np.ascontiguousarray(changed.track_point_indexes[kept]),
            keypoints_xy=np.ascontiguousarray(changed.keypoints_xy[kept]),
            observation_confidence=np.ascontiguousarray(
                changed.observation_confidence[kept]
            ),
            patches=None,
        )
        assert shorter.reference_observations is None

    def test_a_clone_that_cannot_carry_the_references_is_refused(
        self, embedded_patches_sfmr
    ):
        # A changed point count, or new tracks over a renamed image, leaves no
        # way to carry a reference; resetting every row to -1 would cut each
        # bitmap from its observation without a word.
        recon = SfmrReconstruction.load(embedded_patches_sfmr)
        refs = np.zeros(recon.point_count, dtype=np.int32)
        refs[::4] = -1
        recon = recon.clone_with_changes(reference_observations=refs)
        keep = np.ones(recon.point_count, dtype=bool)
        keep[-1] = False
        small = recon.filter_points_by_mask(keep)
        columns = dict(
            positions=np.ascontiguousarray(np.asarray(small.positions_xyzw)),
            colors=np.ascontiguousarray(np.asarray(small.colors)),
            rms_reprojection_errors=np.ascontiguousarray(
                np.asarray(small.rms_reprojection_errors)
            ),
            normals=np.ascontiguousarray(np.asarray(small.normals)),
            track_image_indexes=np.ascontiguousarray(small.track_image_indexes),
            track_feature_indexes=np.zeros(
                len(small.track_image_indexes), dtype=np.uint32
            ),
            track_point_indexes=np.ascontiguousarray(small.track_point_indexes),
            keypoints_xy=np.ascontiguousarray(small.keypoints_xy),
            observation_confidence=np.ascontiguousarray(small.observation_confidence),
            patches=small.patches,
            patch_bitmaps=np.ascontiguousarray(np.asarray(small.patch_bitmaps)),
        )
        if small.normal_confidence is not None:
            columns["normal_confidence"] = np.ascontiguousarray(small.normal_confidence)
        with pytest.raises(ValueError, match="point count changed"):
            recon.clone_with_changes(**columns)
        # Passing the column, remapped by the caller, is accepted.
        shorter = recon.clone_with_changes(
            **columns, reference_observations=small.reference_observations
        )
        np.testing.assert_array_equal(shorter.reference_observations, refs[:-1])
        # An input that names no reference loses nothing, and is accepted.
        unnamed = recon.clone_with_changes(
            reference_observations=np.full(recon.point_count, -1, dtype=np.int32)
        )
        assert np.all(
            unnamed.clone_with_changes(**columns).reference_observations == -1
        )

        # A changed point count with the input's patch frames kept is refused
        # for the frames, which no longer describe the points, not for the
        # references.
        with pytest.raises(ValueError, match="patch frames have"):
            recon.clone_with_changes(positions=columns["positions"])

        # New tracks over a renamed image: no image of the result has the
        # name a reference is carried by.
        names = list(recon.image_names)
        names[0] = "renamed.jpg"
        tracks = dict(
            track_image_indexes=np.ascontiguousarray(recon.track_image_indexes),
            track_feature_indexes=np.zeros(
                len(recon.track_image_indexes), dtype=np.uint32
            ),
            track_point_indexes=np.ascontiguousarray(recon.track_point_indexes),
            keypoints_xy=np.ascontiguousarray(recon.keypoints_xy),
            observation_confidence=np.ascontiguousarray(recon.observation_confidence),
        )
        with pytest.raises(ValueError, match="image_names"):
            recon.clone_with_changes(**tracks, image_names=names)
        # Either change alone carries the references.
        np.testing.assert_array_equal(
            recon.clone_with_changes(**tracks).reference_observations, refs
        )
        np.testing.assert_array_equal(
            recon.clone_with_changes(image_names=names).reference_observations, refs
        )
        # New tracks over images appended, or reordered, carry each reference
        # by its image's name.
        appended = recon.clone_with_changes(
            **tracks,
            image_names=list(recon.image_names) + ["extra.jpg"],
            image_file_hashes=list(recon.image_file_hashes) + [bytes(16)],
            thumbnails_y_x_rgb=None,
        )
        np.testing.assert_array_equal(appended.reference_observations, refs)
        old_names = list(recon.image_names)
        swapped = list(old_names)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        reordered = recon.clone_with_changes(**tracks, image_names=swapped)
        counts = np.asarray(recon.observation_counts).astype(np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
        imgs = np.asarray(recon.track_image_indexes)
        new_refs = np.asarray(reordered.reference_observations)
        for p in range(recon.point_count):
            if refs[p] < 0:
                assert new_refs[p] == -1
                continue
            name = old_names[imgs[offsets[p] + refs[p]]]
            track = imgs[offsets[p] : offsets[p] + counts[p]]
            here = [k for k, i in enumerate(track) if swapped[i] == name]
            assert new_refs[p] == (here[0] if here else -1)

        # A reference is carried by its image's name, which is on one image:
        # a name on two images is refused before any reference is carried.
        dup_names = list(old_names)
        dup_names[1] = dup_names[0]
        with pytest.raises(ValueError, match="repeats image name 0"):
            recon.clone_with_changes(**tracks, image_names=dup_names)

    def test_patches_passed_before_positions_frame_the_new_points(
        self, embedded_patches_sfmr
    ):
        # `patches` sizes the frame by the point count after `positions`,
        # whatever order the two are passed in.
        recon = SfmrReconstruction.load(embedded_patches_sfmr)
        keep = np.ones(recon.point_count, dtype=bool)
        keep[-1] = False
        small = recon.filter_points_by_mask(keep)
        columns = dict(
            patches=small.patches,
            positions=np.ascontiguousarray(np.asarray(small.positions_xyzw)),
            colors=np.ascontiguousarray(np.asarray(small.colors)),
            rms_reprojection_errors=np.ascontiguousarray(
                np.asarray(small.rms_reprojection_errors)
            ),
            normals=np.ascontiguousarray(np.asarray(small.normals)),
            track_image_indexes=np.ascontiguousarray(small.track_image_indexes),
            track_feature_indexes=np.zeros(
                len(small.track_image_indexes), dtype=np.uint32
            ),
            track_point_indexes=np.ascontiguousarray(small.track_point_indexes),
            keypoints_xy=np.ascontiguousarray(small.keypoints_xy),
            observation_confidence=np.ascontiguousarray(small.observation_confidence),
            reference_observations=small.reference_observations,
        )
        if small.normal_confidence is not None:
            columns["normal_confidence"] = np.ascontiguousarray(small.normal_confidence)
        shorter = recon.clone_with_changes(**columns)
        assert shorter.point_count == recon.point_count - 1
        assert list(shorter.patches.point_indexes) == list(small.patches.point_indexes)
        # Without new patches the input's frames are refused, with a message on
        # one line.
        with pytest.raises(ValueError, match="patch frames have") as err:
            recon.clone_with_changes(positions=columns["positions"])
        assert "\n" not in str(err.value)

    def test_references_stay_when_the_bitmaps_change_or_go(
        self, embedded_patches_sfmr, tmp_path
    ):
        # A reference names the observation the point's bitmap is, or is to
        # be, rendered from, so it outlives the bitmaps it was recorded with.
        recon = SfmrReconstruction.load(embedded_patches_sfmr)
        refs = np.zeros(recon.point_count, dtype=np.int32)
        refs[::4] = -1
        recon = recon.clone_with_changes(reference_observations=refs)
        renamed = recon.clone_with_changes(world_space_unit="m")
        np.testing.assert_array_equal(renamed.reference_observations, refs)
        # New bitmaps without their references, a new patch frame for the
        # same points, and dropping the bitmaps each keep the references.
        bitmaps = np.ascontiguousarray(np.asarray(recon.patch_bitmaps))
        for changed in (
            recon.clone_with_changes(patch_bitmaps=bitmaps),
            recon.clone_with_changes(patches=recon.patches),
            recon.clone_with_changes(patch_bitmaps=None),
        ):
            np.testing.assert_array_equal(changed.reference_observations, refs)
        # A file without bitmaps stores, reads and verifies its references.
        bare = recon.clone_with_changes(patch_bitmaps=None)
        assert bare.patch_bitmaps is None
        out = tmp_path / "bare.sfmr"
        bare.save(out)
        assert verify_sfmr(out)[0]
        np.testing.assert_array_equal(read_sfmr(out)["reference_observations"], refs)
        np.testing.assert_array_equal(
            SfmrReconstruction.load(out).reference_observations, refs
        )
        # New references can be set on it too.
        other = np.full(recon.point_count, -1, dtype=np.int32)
        other[1::2] = 0
        np.testing.assert_array_equal(
            bare.clone_with_changes(
                reference_observations=other
            ).reference_observations,
            other,
        )

    def test_a_dict_with_a_frame_and_no_column_writes_none(
        self, embedded_patches_sfmr, tmp_path
    ):
        data = read_sfmr(embedded_patches_sfmr)
        del data["reference_observations"]
        out = tmp_path / "no_column.sfmr"
        write_sfmr(out, data, skip_recompute_depth_stats=True)
        assert np.all(read_sfmr(out)["reference_observations"] == -1)
        assert read_sfmr_metadata(out)["version"] == 23


# ── The patch surface (points3d/patch_height_codes_y_x,
#    points3d/patch_surface_status, tracks/patch_visibility_y_x_bits) ──────

_EXCLUDED = -128


def _surface_columns(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A patch surface for ``data``'s points at its bitmaps' resolution: every
    even point with a patch surface is measured, excludes its four corner
    texels and holds a height code per texel, the rest are unmeasured with
    the default rows, and a point with no patch surface has zero rows; each
    observation's bits are its point's included texels, packed least
    significant bit first in texel order."""
    n_pts = data["positions_xyzw"].shape[0]
    r = data["patch_bitmaps_y_x_rgba"].shape[1]
    heights = np.zeros((n_pts, r, r), dtype=np.int8)
    codes = (np.arange(r * r, dtype=np.int16) * 7 % 255 - 127).astype(np.int8)
    heights[::2] = codes.reshape(r, r)
    for y, x in [(0, 0), (0, r - 1), (r - 1, 0), (r - 1, r - 1)]:
        heights[::2, y, x] = _EXCLUDED
    heights[~points_with_a_patch_surface(data)] = 0
    included = (heights != _EXCLUDED).reshape(n_pts, r * r)
    included[~points_with_a_patch_surface(data)] = False
    bits = np.packbits(included[data["point_indexes"]], axis=1, bitorder="little")
    status = np.zeros(n_pts, dtype=np.uint8)
    status[::2] = 1
    status[~points_with_a_patch_surface(data)] = 0
    # An unmeasured point has every texel included, so every bit 1.
    unmeasured = (status == 0) & points_with_a_patch_surface(data)
    heights[unmeasured] = 0
    full = np.packbits(np.ones(r * r, dtype=bool), bitorder="little")
    bits[unmeasured[data["point_indexes"]]] = full
    return heights, bits, status


_KEYS = ("patch_height_codes_y_x", "patch_visibility_y_x_bits", "patch_surface_status")


def _with_surface(data: dict, columns) -> dict:
    return dict(data, **dict(zip(_KEYS, columns)))


def _rewrite_entry(good: Path, bad: Path, prefix: str, edit) -> None:
    """Copy ``good`` to ``bad`` with the decompressed entry whose name starts
    with ``prefix`` passed through ``edit``."""
    import zipfile
    from compression import zstd

    with zipfile.ZipFile(good) as zin, zipfile.ZipFile(bad, "w") as zout:
        for info in zin.infolist():
            raw = zin.read(info)
            if info.filename.startswith(prefix):
                edited = bytearray(zstd.decompress(raw))
                edit(edited)
                raw = zstd.compress(bytes(edited))
            zout.writestr(info.filename, raw, compress_type=zipfile.ZIP_STORED)


class TestPatchSurface:
    """The patch surface reads and writes as three flat columns, given
    together or not at all; the format crate refuses what breaks its rules,
    and a reconstruction loads a file that holds it and saves it back."""

    def test_round_trip(self, embedded_patches_sfmr, tmp_path):
        data = read_sfmr(embedded_patches_sfmr)
        for key in _KEYS:
            assert data[key] is None
        heights, bits, status = _surface_columns(data)
        assert bits.shape[1] == 2  # 4 x 4 texels, 16 bits
        assert (status == 0).any() and (status == 1).any()
        data = _with_surface(data, (heights, bits, status))

        out = tmp_path / "surface.sfmr"
        write_sfmr(out, data, skip_recompute_depth_stats=True)
        again = read_sfmr(out)
        assert again["patch_height_codes_y_x"].dtype == np.int8
        assert again["patch_visibility_y_x_bits"].dtype == np.uint8
        assert again["patch_surface_status"].dtype == np.uint8
        _assert_columns_identical(data, again)
        np.testing.assert_array_equal(again["patch_surface_status"], status)
        assert verify_sfmr(out) == (True, [])
        assert read_sfmr_metadata(out)["version"] == 23

        # The file states its legend and codings, verbatim.
        import json
        import zipfile
        from compression import zstd

        with zipfile.ZipFile(out) as z:
            points3d = json.loads(zstd.decompress(z.read("points3d/metadata.json.zst")))
            tracks = json.loads(zstd.decompress(z.read("tracks/metadata.json.zst")))
        assert points3d["patch_surface_status_names"] == ["unmeasured", "measured"]
        assert points3d["patch_height_coding"] == {
            "excluded_code": -128,
            "excluded": "a texel holding excluded_code is not part of the patch "
            "and has no height",
            "formula": "height = code * (32 + abs(code)) / 20193 as a real number, "
            "for each code from -127 to 127",
            "unit": "patch half-extents sqrt(|cross(u, v)|), measured from the flat "
            "patch square along the patch normal normalize(cross(u, v)), where u and v "
            "are the point's rows of patch_u_halfvec_xyz and patch_v_halfvec_xyz",
        }
        assert set(tracks["patch_visibility_coding"]) == {
            "bit_index",
            "bit_order",
            "padding",
            "meaning",
        }

    def test_any_without_the_others_is_refused(self, embedded_patches_sfmr, tmp_path):
        data = read_sfmr(embedded_patches_sfmr)
        columns = dict(zip(_KEYS, _surface_columns(data)))
        for left_out in _KEYS:
            given = {k: v for k, v in columns.items() if k != left_out}
            with pytest.raises(ValueError, match=f"was given without '{left_out}'"):
                write_sfmr(tmp_path / "bad.sfmr", dict(data, **given))
        for key in _KEYS:
            with pytest.raises(ValueError, match="given together or not at all"):
                write_sfmr(tmp_path / "bad.sfmr", dict(data, **{key: columns[key]}))

    def test_a_wrong_dtype_names_the_key(self, embedded_patches_sfmr, tmp_path):
        data = read_sfmr(embedded_patches_sfmr)
        heights, bits, status = _surface_columns(data)
        bad = _with_surface(data, (heights.astype(np.uint8), bits, status))
        with pytest.raises(
            TypeError, match="'patch_height_codes_y_x' must be a 3D int8"
        ):
            write_sfmr(tmp_path / "bad.sfmr", bad)
        bad = _with_surface(data, (heights, bits, status.astype(np.int8)))
        with pytest.raises(
            TypeError, match="'patch_surface_status' must be a 1D uint8"
        ):
            write_sfmr(tmp_path / "bad.sfmr", bad)
        bad = _with_surface(data, (heights, bits, status[:-1]))
        with pytest.raises(ValueError, match="patch_surface_status has shape"):
            write_sfmr(tmp_path / "bad.sfmr", bad)

    def test_the_writer_refuses_what_the_format_refuses(
        self, embedded_patches_sfmr, tmp_path
    ):
        data = read_sfmr(embedded_patches_sfmr)
        heights, bits, status = _surface_columns(data)
        # Every even point excludes texel (0, 0); set its observations' bit.
        bad_bits = bits.copy()
        bad_bits[data["point_indexes"] % 2 == 0, 0] |= 1
        out = tmp_path / "bad.sfmr"
        with pytest.raises(ValueError, match="an excluded texel's bit is 0"):
            write_sfmr(out, _with_surface(data, (heights, bad_bits, status)))
        two = status.copy()
        two[0] = 2
        with pytest.raises(ValueError, match="point 0 is 2, not 0 .unmeasured. or 1"):
            write_sfmr(out, _with_surface(data, (heights, bits, two)))
        # Point 0 is measured; marked unmeasured, its rows are not the default.
        lost = status.copy()
        lost[0] = 0
        with pytest.raises(ValueError, match="point 0 is unmeasured and holds"):
            write_sfmr(out, _with_surface(data, (heights, bits, lost)))
        assert not out.exists()

    def test_the_reader_refuses_what_the_format_refuses(
        self, embedded_patches_sfmr, tmp_path
    ):
        data = read_sfmr(embedded_patches_sfmr)
        heights, bits, status = _surface_columns(data)
        data = _with_surface(data, (heights, bits, status))
        good = tmp_path / "good.sfmr"
        write_sfmr(good, data)
        even = int(np.flatnonzero(data["point_indexes"] % 2 == 0)[0])

        def set_bit(raw):
            raw[even * 2] |= 1

        def set_two(raw):
            raw[0] = 2

        def clear_unmeasured(raw):
            # Point 1 is unmeasured; its observations' bit at texel 0 goes to 0.
            (j,) = np.flatnonzero(data["point_indexes"] == 1)[:1]
            raw[int(j) * 2] &= 0xFE

        for prefix, edit, message in [
            (
                "tracks/patch_visibility_y_x_bits.",
                set_bit,
                "an excluded texel's bit is 0",
            ),
            (
                "points3d/patch_surface_status.",
                set_two,
                "point 0 is 2, past the 2 names its legend gives",
            ),
            (
                "tracks/patch_visibility_y_x_bits.",
                clear_unmeasured,
                "point 1 is unmeasured",
            ),
        ]:
            bad = tmp_path / "bad.sfmr"
            _rewrite_entry(good, bad, prefix, edit)
            with pytest.raises(OSError, match=message):
                read_sfmr(bad)
            ok, errors = verify_sfmr(bad)
            assert not ok
            assert any(message in e for e in errors), errors

    def test_a_reconstruction_loads_it_and_saves_it_back(
        self, embedded_patches_sfmr, tmp_path
    ):
        data = read_sfmr(embedded_patches_sfmr)
        heights, bits, status = _surface_columns(data)
        data = _with_surface(data, (heights, bits, status))
        out = Path(embedded_patches_sfmr).with_name("surface.sfmr")
        write_sfmr(out, data)
        recon = SfmrReconstruction.load(out)
        assert recon.patch_surface_resolution == heights.shape[1]
        for got, expected in [
            (recon.patch_height_codes_y_x, heights),
            (recon.patch_visibility_y_x_bits, bits),
            (recon.patch_surface_status, status),
        ]:
            np.testing.assert_array_equal(got, expected)
            assert got.dtype == expected.dtype
            assert not got.flags.writeable
        # A load and a save change no content.
        resaved = Path(embedded_patches_sfmr).with_name("resaved.sfmr")
        recon.save(resaved)
        assert read_sfmr_content_hash(resaved) == read_sfmr_content_hash(out)
        again = read_sfmr(resaved)
        np.testing.assert_array_equal(again["patch_height_codes_y_x"], heights)
        np.testing.assert_array_equal(again["patch_visibility_y_x_bits"], bits)
        np.testing.assert_array_equal(again["patch_surface_status"], status)
        built = SfmrReconstruction.from_data(out.parent, data)
        np.testing.assert_array_equal(built.patch_height_codes_y_x, heights)
        np.testing.assert_array_equal(built.patch_surface_status, status)

    def test_a_reconstruction_without_it_has_none(self, embedded_patches_sfmr):
        recon = SfmrReconstruction.load(embedded_patches_sfmr)
        assert recon.patch_height_codes_y_x is None
        assert recon.patch_visibility_y_x_bits is None
        assert recon.patch_surface_status is None
        assert recon.patch_surface_resolution is None


class TestPatchColumnValidation:
    def test_wrong_dtype_names_the_key(self, embedded_patches_sfmr, tmp_path):
        data = read_sfmr(embedded_patches_sfmr)
        data["patch_u_halfvec_xyz"] = data["patch_u_halfvec_xyz"].astype(np.float64)
        with pytest.raises(TypeError, match="'patch_u_halfvec_xyz' must be"):
            write_sfmr(tmp_path / "bad.sfmr", data, skip_recompute_depth_stats=True)

    def test_wrong_shape_names_the_key(self, embedded_patches_sfmr, tmp_path):
        data = read_sfmr(embedded_patches_sfmr)
        n_pts = data["positions_xyzw"].shape[0]
        data["patch_v_halfvec_xyz"] = np.zeros((n_pts, 2), dtype=np.float32)
        with pytest.raises(ValueError, match=r"'patch_v_halfvec_xyz' must have shape"):
            write_sfmr(tmp_path / "bad.sfmr", data, skip_recompute_depth_stats=True)

    def test_wrong_bitmap_shape_names_the_key(self, embedded_patches_sfmr, tmp_path):
        data = read_sfmr(embedded_patches_sfmr)
        n_pts = data["positions_xyzw"].shape[0]
        data["patch_bitmaps_y_x_rgba"] = np.zeros((n_pts, 4, 4, 3), dtype=np.uint8)
        with pytest.raises(
            ValueError, match=r"'patch_bitmaps_y_x_rgba' must have shape"
        ):
            write_sfmr(tmp_path / "bad.sfmr", data, skip_recompute_depth_stats=True)


# ── Per-point constraints (points3d/point_constraints,
#    /constraint_distances, /constraint_reference_images) ──────────────────

_NO_REFERENCE_IMAGE = np.uint32(0xFFFFFFFF)
# The column is numeric, and this is the numbering every column reaching Python
# is on -- the module constant is what a consumer labels a code with.
_FREE, _RANGED, _HELD = 0, 1, 2


def _constraint_columns(positions_xyzw, n_img):
    """Hold the first finite point and range the second at 12.5 from image 0.

    Returns the triple, plus the two point indexes it constrained, so a caller
    can assert on the rows it wrote rather than on a fixed index.
    """
    n = positions_xyzw.shape[0]
    finite = np.flatnonzero(positions_xyzw[:, 3] != 0.0)
    assert finite.size >= 2 and n_img >= 1
    held, ranged = int(finite[0]), int(finite[1])

    constraints = np.zeros(n, dtype=np.uint8)
    constraints[held] = _HELD
    constraints[ranged] = _RANGED
    distance = np.full(n, np.nan)
    distance[ranged] = 12.5
    reference = np.full(n, _NO_REFERENCE_IMAGE, dtype=np.uint32)
    reference[ranged] = 0
    return (constraints, distance, reference), held, ranged


class TestPointConstraints:
    def test_dict_round_trip(self, seoul_bull_sfmr_only, tmp_path):
        # The three columns go out through `write_sfmr` and come back through
        # `read_sfmr` unchanged, and the file still verifies.
        data = read_sfmr(seoul_bull_sfmr_only)
        assert data["point_constraints"] is None
        (constraints, distance, reference), held, ranged = _constraint_columns(
            data["positions_xyzw"], len(data["image_names"])
        )
        data["point_constraints"] = constraints
        data["constraint_distances"] = distance
        data["constraint_reference_images"] = reference

        out = tmp_path / "constrained.sfmr"
        write_sfmr(out, data, skip_recompute_depth_stats=True)
        reloaded = read_sfmr(out)
        _assert_columns_identical(data, reloaded)

        valid, errors = verify_sfmr(out)
        assert valid, errors
        assert reloaded["constraint_distances"][ranged] == 12.5

        # The column stays a uint8 array, and the module constant is what names
        # its codes.
        codes = reloaded["point_constraints"]
        assert codes.dtype == np.uint8
        assert POINT_CONSTRAINT_NAMES == ("free", "ranged", "held")
        assert POINT_CONSTRAINT_NAMES[codes[held]] == "held"
        assert POINT_CONSTRAINT_NAMES[codes[ranged]] == "ranged"

    def test_all_free_columns_are_dropped(self, seoul_bull_sfmr_only, tmp_path):
        # An all-free set says what carrying no set says, so it is not written.
        data = read_sfmr(seoul_bull_sfmr_only)
        n = data["positions_xyzw"].shape[0]
        data["point_constraints"] = np.zeros(n, dtype=np.uint8)
        data["constraint_distances"] = np.full(n, np.nan)
        data["constraint_reference_images"] = np.full(
            n, _NO_REFERENCE_IMAGE, dtype=np.uint32
        )

        out = tmp_path / "free.sfmr"
        write_sfmr(out, data, skip_recompute_depth_stats=True)
        assert read_sfmr(out)["point_constraints"] is None

    def test_finite_distance_needs_a_real_image(self, seoul_bull_sfmr_only, tmp_path):
        data = read_sfmr(seoul_bull_sfmr_only)
        (constraints, distance, reference), _held, ranged = _constraint_columns(
            data["positions_xyzw"], len(data["image_names"])
        )
        reference[ranged] = 10_000
        data["point_constraints"] = constraints
        data["constraint_distances"] = distance
        data["constraint_reference_images"] = reference
        with pytest.raises(ValueError, match="past the"):
            write_sfmr(tmp_path / "bad.sfmr", data, skip_recompute_depth_stats=True)

    def test_columns_survive_a_point_filter(self, seoul_bull_sfmr_only, tmp_path):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        (constraints, distance, reference), held, ranged = _constraint_columns(
            np.asarray(recon.positions_xyzw), len(recon.image_names)
        )
        recon = recon.clone_with_changes(
            point_constraints=constraints,
            constraint_distances=distance,
            constraint_reference_images=reference,
        )

        # Drop everything but the two constrained points, in their own order.
        mask = np.zeros(recon.point_count, dtype=bool)
        mask[[held, ranged]] = True
        out = recon.filter_points_by_mask(mask)

        assert out.point_count == 2
        npt = np.asarray(out.point_constraints)
        assert list(npt) == [_HELD, _RANGED]
        assert np.isnan(np.asarray(out.constraint_distances)[0])
        assert np.asarray(out.constraint_distances)[1] == 12.5
        assert list(np.asarray(out.constraint_reference_images)) == [
            _NO_REFERENCE_IMAGE,
            0,
        ]

    def test_dropping_the_referenced_image_frees_the_point(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        (constraints, distance, reference), held, ranged = _constraint_columns(
            np.asarray(recon.positions_xyzw), len(recon.image_names)
        )
        recon = recon.clone_with_changes(
            point_constraints=constraints,
            constraint_distances=distance,
            constraint_reference_images=reference,
        )
        n_img = len(recon.image_names)

        # Image 0 kept, at a new index: the distance follows it.
        order = np.array(list(range(1, n_img)) + [0], dtype=np.uint32)
        kept = recon.subset_by_image_indices(order, False)
        assert np.asarray(kept.point_constraints)[ranged] == _RANGED
        assert np.asarray(kept.constraint_reference_images)[ranged] == n_img - 1

        # Image 0 gone: nothing is left to measure the distance from, so the
        # point is released.
        dropped = recon.subset_by_image_indices(
            np.arange(1, n_img, dtype=np.uint32), False
        )
        assert np.asarray(dropped.point_constraints)[ranged] == _FREE
        assert np.isnan(np.asarray(dropped.constraint_distances)[ranged])
        assert (
            np.asarray(dropped.constraint_reference_images)[ranged]
            == _NO_REFERENCE_IMAGE
        )
        # A held point names no image, so the same subset leaves it held.
        assert np.asarray(dropped.point_constraints)[held] == _HELD

    def test_the_triple_must_be_passed_together(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        with pytest.raises(ValueError, match="passed together"):
            recon.clone_with_changes(
                point_constraints=np.zeros(recon.point_count, dtype=np.uint8)
            )

    def test_a_code_outside_the_numbering_is_refused(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        # The codes are the canonical numbering, so a column carrying anything
        # else has no name and is not written.
        data = read_sfmr(seoul_bull_sfmr_only)
        (constraints, distance, reference), _held, _ranged = _constraint_columns(
            data["positions_xyzw"], len(data["image_names"])
        )
        constraints[0] = len(POINT_CONSTRAINT_NAMES)
        data["point_constraints"] = constraints
        data["constraint_distances"] = distance
        data["constraint_reference_images"] = reference
        with pytest.raises(ValueError, match="its legend gives"):
            write_sfmr(tmp_path / "bad.sfmr", data, skip_recompute_depth_stats=True)


class TestSharedColumnsAreReadOnly:
    """The thumbnail array is a zero-copy view of a buffer that every clone of
    the reconstruction shares, so the view is read-only: a write from Python
    would land in every sharer at once."""

    def test_thumbnails_view_is_read_only(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        view = recon.thumbnails_y_x_rgb
        assert not view.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            view[0, 0, 0, 0] = 1

    def test_a_write_to_a_copy_reaches_no_clone(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        clone = recon.clone_with_changes()
        before = np.asarray(recon.thumbnails_y_x_rgb).copy()
        edited = recon.thumbnails_y_x_rgb.copy()
        edited[0, 0, 0, 0] = (int(edited[0, 0, 0, 0]) + 1) % 256
        assert np.array_equal(np.asarray(recon.thumbnails_y_x_rgb), before)
        assert np.array_equal(np.asarray(clone.thumbnails_y_x_rgb), before)


class TestNormals:
    """``write_sfmr`` writes the dict's ``normals_xyz`` as given in both modes
    of ``skip_recompute_depth_stats``; a missing key gets mean-viewing normals
    and an explicit ``None`` gets none."""

    def _mean_viewing(self, data: dict, tmp_path, skip: bool = False) -> np.ndarray:
        data = dict(data)
        del data["normals_xyz"]
        out = tmp_path / f"keyless_{skip}.sfmr"
        write_sfmr(out, data, skip_recompute_depth_stats=skip)
        return read_sfmr(out)["normals_xyz"]

    @pytest.mark.parametrize("skip", [False, True])
    def test_a_read_dict_writes_back_its_normals(
        self, seoul_bull_ground_truth_sfmr, tmp_path, skip
    ):
        data = without_odd_finite_frames(read_sfmr(seoul_bull_ground_truth_sfmr))
        normals = data["normals_xyz"]

        out = tmp_path / "roundtrip.sfmr"
        write_sfmr(out, data, skip_recompute_depth_stats=skip)
        written = read_sfmr(out)["normals_xyz"]
        # A finite point with a patch takes its frame's normalize(u x v), which
        # version 16 derives; every other row is written back as it was read.
        u, v = data["patch_u_halfvec_xyz"], data["patch_v_halfvec_xyz"]
        derived = (data["positions_xyzw"][:, 3] != 0.0) & np.any(u != 0.0, axis=1)
        assert derived.any() and not derived.all()
        cross = np.cross(u[derived].astype(np.float64), v[derived].astype(np.float64))
        frame_normals = cross / np.linalg.norm(cross, axis=1, keepdims=True)
        np.testing.assert_allclose(written[derived], frame_normals, atol=1e-6)
        # The finite rows without a frame hold normals that are not their
        # mean-viewing ones, so a write that replaced them would be seen.
        unpatched = (data["positions_xyzw"][:, 3] != 0.0) & ~derived
        assert unpatched.any()
        mean_viewing = self._mean_viewing(data, tmp_path)
        assert not np.allclose(normals[unpatched], mean_viewing[unpatched], atol=1e-3)
        assert written[~derived].tobytes() == normals[~derived].tobytes()

    def test_a_missing_key_gets_mean_viewing_normals(
        self, seoul_bull_ground_truth_sfmr, tmp_path
    ):
        data = read_sfmr(seoul_bull_ground_truth_sfmr)
        mean_viewing = self._mean_viewing(data, tmp_path)
        assert mean_viewing.shape == data["normals_xyz"].shape
        finite = data["positions_xyzw"][:, 3] != 0.0
        np.testing.assert_allclose(
            np.linalg.norm(mean_viewing[finite], axis=1), 1.0, atol=1e-5
        )
        # Every row is filled, as an all-zero array is, whichever mode writes it.
        zeros = dict(data, normals_xyz=np.zeros_like(data["normals_xyz"]))
        out = tmp_path / "zeros.sfmr"
        write_sfmr(out, zeros)
        assert read_sfmr(out)["normals_xyz"].tobytes() == mean_viewing.tobytes()
        assert (
            self._mean_viewing(data, tmp_path, skip=True).tobytes()
            == mean_viewing.tobytes()
        )

    def test_none_writes_no_normals(self, seoul_bull_ground_truth_sfmr, tmp_path):
        data = read_sfmr(seoul_bull_ground_truth_sfmr)
        data["normals_xyz"] = None
        # A confidence rates the stored normals, so it goes with them.
        data["normal_confidence"] = None
        out = tmp_path / "no_normals.sfmr"
        write_sfmr(out, data)
        assert read_sfmr(out)["normals_xyz"] is None

    def test_a_wrong_shape_is_refused(self, seoul_bull_ground_truth_sfmr, tmp_path):
        data = read_sfmr(seoul_bull_ground_truth_sfmr)
        data["normals_xyz"] = data["normals_xyz"][:-1]
        with pytest.raises(ValueError, match="normals_xyz"):
            write_sfmr(tmp_path / "bad.sfmr", data)


class TestRetiredLineage:
    """Versions 9 to 11 of the format defined an optional top-level ``lineage``
    key. The format no longer defines it: a file that carries one reads with
    the key skipped, and nothing writes one."""

    def test_a_file_with_a_lineage_key_reads_and_writes_without_it(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        lineage = [
            {
                "hash": "0123456789abcdef0123456789abcdef",
                "kind": "base",
                "map": {
                    "form": "monotone",
                    "source_rows": 12,
                    "deleted": [3],
                    "created": [],
                },
            }
        ]

        def add_lineage(entry: bytearray) -> None:
            metadata = json.loads(entry)
            entry[:] = json.dumps({**metadata, "lineage": lineage}).encode()

        old = tmp_path / "with_lineage.sfmr"
        _rewrite_entry(seoul_bull_sfmr_only, old, "metadata.json.zst", add_lineage)
        assert "lineage" not in read_sfmr_metadata(old)
        assert "lineage" not in SfmrReconstruction.load(old).metadata()
        data = read_sfmr(old)
        assert "lineage" not in data["metadata"]

        out = tmp_path / "again.sfmr"
        write_sfmr(out, data)
        assert verify_sfmr(out) == (True, [])
        with zipfile.ZipFile(out) as z:
            stored = json.loads(zstd.decompress(z.read("metadata.json.zst")))
        assert "lineage" not in stored

        # A dict that holds the key is refused, as for any unknown key.
        data["metadata"]["lineage"] = lineage
        with pytest.raises(ValueError, match="metadata has unexpected key 'lineage'"):
            write_sfmr(out, data)


class TestOptionalThumbnails:
    """A reconstruction may carry no thumbnails, and
    every binding hands that absence through as ``None`` rather than filling
    it in."""

    def test_clone_with_changes_none_drops_the_column(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        assert recon.thumbnails_y_x_rgb is not None
        bare = recon.clone_with_changes(thumbnails_y_x_rgb=None)
        assert bare.thumbnails_y_x_rgb is None
        # Every row of everything else is kept.
        assert bare.image_count == recon.image_count
        assert bare.point_count == recon.point_count
        assert bare.observation_count == recon.observation_count
        # The input is untouched.
        assert recon.thumbnails_y_x_rgb is not None

    def test_a_save_without_thumbnails_loads_without_them(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        out = tmp_path / "bare.sfmr"
        recon.clone_with_changes(thumbnails_y_x_rgb=None).save(out)
        loaded = SfmrReconstruction.load(out)
        assert loaded.thumbnails_y_x_rgb is None
        assert loaded.metadata()["version"] == 23
        ok, errors = verify_sfmr(out)
        assert ok, errors

    def test_read_and_write_sfmr_accept_the_absent_column(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        data = read_sfmr(seoul_bull_sfmr_only)
        original = data["thumbnails_y_x_rgb"]
        data["thumbnails_y_x_rgb"] = None
        out = tmp_path / "bare.sfmr"
        write_sfmr(out, data)
        again = read_sfmr(out)
        assert again["thumbnails_y_x_rgb"] is None
        # And the key may be left out altogether.
        del data["thumbnails_y_x_rgb"]
        write_sfmr(tmp_path / "keyless.sfmr", data)
        assert read_sfmr(tmp_path / "keyless.sfmr")["thumbnails_y_x_rgb"] is None
        # Putting the column back round-trips it.
        data["thumbnails_y_x_rgb"] = original
        write_sfmr(tmp_path / "back.sfmr", data)
        assert np.array_equal(
            read_sfmr(tmp_path / "back.sfmr")["thumbnails_y_x_rgb"], original
        )

    def test_a_wrong_shaped_column_is_refused(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        with pytest.raises(ValueError, match="thumbnails_y_x_rgb"):
            recon.clone_with_changes(
                thumbnails_y_x_rgb=np.zeros((recon.image_count, 64, 64, 3), np.uint8)
            )

    def test_patch_bitmap_resolution_reads_no_pixels(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        assert recon.patch_bitmap_resolution is None


class TestMinimalSave:
    """``save(minimal=True)`` writes the metadata half of a minimal file through
    ``SfmrReconstruction::clear_minimal_metadata``, the definition the viewer's
    Save As Minimal shares, after the stamp every ``operation`` save writes."""

    def test_a_minimal_save_records_no_machine_and_no_history(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        workspace = Path(recon.workspace_dir)
        out = tmp_path / "published" / "minimal.sfmr"
        out.parent.mkdir()
        recon.save(
            out,
            operation="xform",
            tool_options={"transforms": ["Minimal"]},
            minimal=True,
        )
        meta = read_sfmr_metadata(out)
        assert meta["workspace"]["absolute_path"] == ""
        assert meta["tool_options"] == {"transforms": ["Minimal"]}
        assert meta["operation"] == "xform"
        assert meta["tool"] == "sfmtool"
        # The relative path is recomputed from where the file now is.
        loaded = SfmrReconstruction.load(out)
        assert Path(loaded.workspace_dir) == workspace

    def test_an_ordinary_save_keeps_the_path_and_merges_the_options(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        inherited = dict(recon.metadata()["tool_options"])
        out = tmp_path / "ordinary.sfmr"
        recon.save(out, operation="xform", tool_options={"transforms": ["Nothing"]})
        meta = read_sfmr_metadata(out)
        assert meta["workspace"]["absolute_path"] == str(recon.workspace_dir)
        assert meta["tool_options"] == {**inherited, "transforms": ["Nothing"]}


class TestPerImageIntrinsicAdjustments:
    """A .sfmr file stores per image an adjustment of its camera's focal
    and principal point."""

    def test_a_file_without_them_reads_none_and_empty_lists(self, seoul_bull_sfmr_only):
        data = read_sfmr(seoul_bull_sfmr_only)
        assert data["focal_adjustments"] is None
        assert data["principal_point_adjustments_xy"] is None
        assert data["per_image_adjustments"] == [[] for _ in data["cameras"]]

    def test_zero_columns_and_the_camera_key_round_trip(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        data = read_sfmr(seoul_bull_sfmr_only)
        n_img = len(data["image_names"])
        data["per_image_adjustments"] = [
            ["focal", "principal_point"] for _ in data["cameras"]
        ]
        data["focal_adjustments"] = np.zeros(n_img)
        data["principal_point_adjustments_xy"] = np.zeros((n_img, 2))
        out = tmp_path / "flagged.sfmr"
        write_sfmr(out, data)
        again = read_sfmr(out)
        assert read_sfmr_metadata(out)["version"] == 23
        assert again["per_image_adjustments"] == data["per_image_adjustments"]
        assert again["focal_adjustments"].dtype == np.float64
        assert again["focal_adjustments"].shape == (n_img,)
        assert again["principal_point_adjustments_xy"].shape == (n_img, 2)
        assert not again["focal_adjustments"].any()
        ok, errors = verify_sfmr(out)
        assert ok, errors

    def test_a_non_zero_adjustment_round_trips_bit_for_bit(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        data = read_sfmr(seoul_bull_sfmr_only)
        n_img = len(data["image_names"])
        data["per_image_adjustments"] = [
            ["focal", "principal_point"] for _ in data["cameras"]
        ]
        rng = np.random.default_rng(13)
        data["focal_adjustments"] = rng.normal(0.0, 0.01, n_img)
        data["principal_point_adjustments_xy"] = rng.normal(0.0, 0.01, (n_img, 2))
        out = tmp_path / "adjusted.sfmr"
        write_sfmr(out, data)
        again = read_sfmr(out)
        assert again["per_image_adjustments"] == data["per_image_adjustments"]
        assert (
            again["focal_adjustments"].tobytes() == data["focal_adjustments"].tobytes()
        )
        assert (
            again["principal_point_adjustments_xy"].tobytes()
            == data["principal_point_adjustments_xy"].tobytes()
        )
        ok, errors = verify_sfmr(out)
        assert ok, errors

        # The reconstruction reads them too, and applies them.
        recon = SfmrReconstruction.load(out)
        assert recon.focal_adjustments.tobytes() == data["focal_adjustments"].tobytes()
        assert (
            recon.principal_point_adjustments_xy.tobytes()
            == data["principal_point_adjustments_xy"].tobytes()
        )
        assert recon.per_image_adjustments == data["per_image_adjustments"]
        camera = recon.cameras[int(recon.camera_indexes[2])]
        fx, _ = camera.focal_lengths
        assert recon.image_intrinsics(2).focal_lengths[0] == pytest.approx(
            fx * (1.0 + data["focal_adjustments"][2])
        )

    def test_a_column_without_the_key_is_refused(self, seoul_bull_sfmr_only, tmp_path):
        data = read_sfmr(seoul_bull_sfmr_only)
        data["focal_adjustments"] = np.zeros(len(data["image_names"]))
        with pytest.raises(ValueError, match="no camera lists"):
            write_sfmr(tmp_path / "unlisted.sfmr", data)

    def test_image_intrinsics_is_the_camera_without_an_adjustment(
        self, seoul_bull_sfmr_only
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        cameras = recon.cameras
        for i, c in enumerate(recon.camera_indexes):
            assert recon.image_intrinsics(i) == cameras[c]
        with pytest.raises(IndexError):
            recon.image_intrinsics(recon.image_count)

    def test_image_intrinsics_applies_an_adjustment_held_in_memory(
        self, embedded_patches_sfmr
    ):
        data = read_sfmr(embedded_patches_sfmr)
        n_img = len(data["image_names"])
        data["per_image_adjustments"] = [
            ["focal", "principal_point"] for _ in data["cameras"]
        ]
        data["focal_adjustments"] = np.zeros(n_img)
        data["focal_adjustments"][1] = 0.02
        data["principal_point_adjustments_xy"] = np.zeros((n_img, 2))
        data["principal_point_adjustments_xy"][1] = [0.01, -0.005]
        recon = SfmrReconstruction.from_data(Path(embedded_patches_sfmr).parent, data)

        camera = recon.cameras[int(recon.camera_indexes[1])]
        adjusted = recon.image_intrinsics(1)
        short_side = min(camera.width, camera.height)
        fx, fy = camera.focal_lengths
        cx, cy = camera.principal_point
        assert adjusted.focal_lengths == (fx * (1 + 0.02), fy * (1 + 0.02))
        assert adjusted.principal_point == (
            cx + 0.01 * short_side,
            cy - 0.005 * short_side,
        )
        assert recon.image_intrinsics(0) == recon.cameras[int(recon.camera_indexes[0])]
        # A save keeps them, and a load reads them back.
        out = Path(embedded_patches_sfmr).parent / "adjusted.sfmr"
        recon.save(out)
        loaded = SfmrReconstruction.load(out)
        assert loaded.image_intrinsics(1) == adjusted
        assert loaded.focal_adjustments[1] == 0.02


class TestPerImageLensCorrections:
    """A .sfmr file stores per image a radial B-spline correction and
    rolling-shutter rates, and per camera a rolling-shutter scanlines setting.

    The dicts and a reconstruction read and write both corrections and the
    scanlines setting as stored, together or each on its own."""

    def test_a_file_without_them_reads_none(self, seoul_bull_sfmr_only):
        data = read_sfmr(seoul_bull_sfmr_only)
        assert data["radial_bspline_adjustments"] is None
        assert data["rolling_shutter_rates_xyz"] is None
        assert data["rolling_shutter_scanlines"] == [None for _ in data["cameras"]]

    def test_a_scanlines_setting_round_trips_through_the_dicts(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        data = read_sfmr(seoul_bull_sfmr_only)
        plain = tmp_path / "plain.sfmr"
        write_sfmr(plain, data)
        settings = ["COLUMNS"] + [None] * (len(data["cameras"]) - 1)
        data["rolling_shutter_scanlines"] = settings
        out = tmp_path / "scanlines.sfmr"
        write_sfmr(out, data)
        again = read_sfmr(out)
        assert read_sfmr_metadata(out)["version"] == 23
        assert again["rolling_shutter_scanlines"] == settings
        assert again["radial_bspline_adjustments"] is None
        assert again["rolling_shutter_rates_xyz"] is None
        ok, errors = verify_sfmr(out)
        assert ok, errors
        # The setting is part of the cameras section, and of nothing else.
        before = read_sfmr(plain)["content_hash"]
        after = again["content_hash"]
        assert after["cameras_xxh128"] != before["cameras_xxh128"]
        assert after["images_xxh128"] == before["images_xxh128"]

    def test_a_malformed_scanlines_list_is_refused(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        data = read_sfmr(seoul_bull_sfmr_only)
        data["rolling_shutter_scanlines"] = ["UNKNOWN"] * len(data["cameras"])
        with pytest.raises(ValueError, match='"UNKNOWN"'):
            write_sfmr(tmp_path / "unknown.sfmr", data)
        data["rolling_shutter_scanlines"] = ["ROWS"] * (len(data["cameras"]) + 1)
        with pytest.raises(ValueError, match="one per camera"):
            write_sfmr(tmp_path / "long.sfmr", data)

    @pytest.mark.parametrize(
        ("name", "key", "width"),
        [
            ("radial_bspline", "radial_bspline_adjustments", 2),
            ("rolling_shutter", "rolling_shutter_rates_xyz", 3),
        ],
    )
    def test_a_dict_that_varies_a_correction_round_trips(
        self, seoul_bull_sfmr_only, tmp_path, name, key, width
    ):
        data = read_sfmr(seoul_bull_sfmr_only)
        # Both corrections are defined on an SFMTOOL_PINHOLE camera.
        data["cameras"] = [c.refit("SFMTOOL_PINHOLE")[0] for c in data["cameras"]]
        n_img = len(data["image_names"])
        data["per_image_adjustments"] = [[name] for _ in data["cameras"]]
        data["rolling_shutter_scanlines"] = ["ROWS" for _ in data["cameras"]]
        values = np.zeros((n_img, width))
        values[1] = np.linspace(1e-3, -2e-3, width)
        values[4] = 1.0 / 3.0 * 1e-2
        data[key] = values
        out = tmp_path / f"{name}.sfmr"
        write_sfmr(out, data)
        again = read_sfmr(out)
        assert again["per_image_adjustments"] == data["per_image_adjustments"]
        assert again["rolling_shutter_scanlines"] == data["rolling_shutter_scanlines"]
        assert again[key].tobytes() == values.tobytes()
        ok, errors = verify_sfmr(out)
        assert ok, errors
        # A reconstruction holds them, and a save and a load keep them.
        recon = SfmrReconstruction.from_data(Path(seoul_bull_sfmr_only).parent, data)
        assert recon.per_image_adjustments == [[name] for _ in data["cameras"]]
        np.testing.assert_array_equal(getattr(recon, key), values)
        saved = tmp_path / f"{name}_saved.sfmr"
        recon.save(saved)
        loaded = SfmrReconstruction.load(saved)
        assert getattr(loaded, key).tobytes() == values.tobytes()
        assert loaded.image_intrinsics(1) == recon.image_intrinsics(1)
        assert loaded.image_intrinsics(1) != loaded.cameras[0]

    def test_a_reconstruction_keeps_a_scanlines_setting(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        data = read_sfmr(seoul_bull_sfmr_only)
        settings = ["ROWS" for _ in data["cameras"]]
        data["rolling_shutter_scanlines"] = settings
        built = SfmrReconstruction.from_data(Path(seoul_bull_sfmr_only).parent, data)
        assert built.rolling_shutter_scanlines == settings
        assert built.per_image_adjustments == [[] for _ in data["cameras"]]
        out = Path(seoul_bull_sfmr_only).parent / "scanlines.sfmr"
        write_sfmr(out, data)
        loaded = SfmrReconstruction.load(out)
        assert loaded.rolling_shutter_scanlines == settings
        again = tmp_path / "again.sfmr"
        loaded.save(again)
        assert read_sfmr(again)["rolling_shutter_scanlines"] == settings

    def test_clone_with_changes_sets_the_new_names(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        n = len(recon.cameras)
        flagged = recon.clone_with_changes(
            per_image_adjustments=[["rolling_shutter"] for _ in range(n)],
            rolling_shutter_scanlines=["COLUMNS" for _ in range(n)],
        )
        assert flagged.per_image_adjustments == [["rolling_shutter"]] * n
        assert flagged.rolling_shutter_scanlines == ["COLUMNS"] * n
        np.testing.assert_array_equal(
            flagged.rolling_shutter_rates_xyz, np.zeros((recon.image_count, 3))
        )
        # None clears every camera's setting; a list must have one per camera.
        cleared = flagged.clone_with_changes(rolling_shutter_scanlines=None)
        assert cleared.rolling_shutter_scanlines == [None] * n
        with pytest.raises(ValueError, match="one per camera"):
            recon.clone_with_changes(rolling_shutter_scanlines=["ROWS"] * (n + 1))
        with pytest.raises(ValueError, match='"UNKNOWN"'):
            recon.clone_with_changes(rolling_shutter_scanlines=["UNKNOWN"] * n)
        with pytest.raises(ValueError, match=r"shape \(N, 3\)"):
            recon.clone_with_changes(
                rolling_shutter_rates_xyz=np.zeros((recon.image_count, 2))
            )
        with pytest.raises(ValueError, match="must match image count"):
            recon.clone_with_changes(radial_bspline_adjustments=np.zeros((1, 2)))


def _sample_measurements_dict() -> dict:
    """The columns of five valid distance measurements exercising all five
    length units, a same-image pair, cross-image pairs, UTF-8 labels, and a row
    with no stated distance (NaN) and no endpoint A (0xFFFFFFFF with NaN
    coordinates): the value of `annotations["distance"]`."""
    return {
        "distances": np.array([150.0, np.nan, 1.25, 12.0, 6.5], dtype=np.float32),
        "units": np.array([0, 1, 2, 3, 4], dtype=np.uint8),
        "image_indexes": np.array(
            [[0, 0], [0xFFFFFFFF, 1], [2, 5], [3, 4], [1, 6]], dtype=np.uint32
        ),
        "endpoints_xy": np.array(
            [
                [[10.5, 20.25], [100.0, 200.5]],
                [[np.nan, np.nan], [120.25, 250.75]],
                [[50.0, 60.0], [70.0, 80.0]],
                [[1.0, 2.0], [260.5, 470.25]],
                [[135.0, 240.0], [200.0, 300.0]],
            ],
            dtype=np.float32,
        ),
        "labels": ["ruler — 150 mm", "shelf", "αβγ", "bench width", "door height"],
    }


def _assert_measurements_identical(annotations: dict, rhs: dict) -> None:
    """`annotations`, a dict of kinds, holds the distance columns `rhs` and
    no other kind."""
    assert set(annotations.keys()) == {"distance"}
    lhs = annotations["distance"]
    assert set(lhs.keys()) == {
        "distances",
        "units",
        "image_indexes",
        "endpoints_xy",
        "labels",
    }
    assert set(rhs.keys()) == set(lhs.keys())
    for key in ("distances", "units", "image_indexes", "endpoints_xy"):
        assert lhs[key].dtype == rhs[key].dtype, key
        assert lhs[key].shape == rhs[key].shape, key
        assert lhs[key].tobytes() == rhs[key].tobytes(), key
    assert lhs["labels"] == rhs["labels"]


class TestMeasurementsIo:
    """`.sfmr` `annotations/distance/` dict I/O, the `"distance"` kind of
    `annotations`, and `LENGTH_UNIT_NAMES`."""

    def test_length_unit_names(self):
        assert isinstance(LENGTH_UNIT_NAMES, tuple)
        assert LENGTH_UNIT_NAMES == ("mm", "cm", "m", "in", "ft")

    def test_absent_measurements_read_as_none(
        self, seoul_bull_ground_truth_sfmr, tmp_path
    ):
        data = read_sfmr(seoul_bull_ground_truth_sfmr)
        assert data["annotations"] is None
        assert "annotation_distance_count" not in read_sfmr_metadata(
            seoul_bull_ground_truth_sfmr
        )

        # Writing without the key or with None writes a valid file with None.
        out_none = tmp_path / "none.sfmr"
        write_sfmr(out_none, data)
        assert read_sfmr(out_none)["annotations"] is None
        assert "annotation_distance_count" not in read_sfmr_metadata(out_none)
        assert verify_sfmr(out_none) == (True, [])

        del data["annotations"]
        out_omitted = tmp_path / "omitted.sfmr"
        write_sfmr(out_omitted, data)
        assert read_sfmr(out_omitted)["annotations"] is None
        assert verify_sfmr(out_omitted) == (True, [])

    def test_round_trip_with_measurements(self, seoul_bull_ground_truth_sfmr, tmp_path):
        data = read_sfmr(seoul_bull_ground_truth_sfmr)
        plain = tmp_path / "plain.sfmr"
        write_sfmr(plain, data)
        plain_hash = read_sfmr(plain)["content_hash"]

        m = _sample_measurements_dict()
        data["annotations"] = {"distance": m}
        out = tmp_path / "measured.sfmr"
        write_sfmr(out, data)

        ok, errors = verify_sfmr(out)
        assert ok, errors

        meta = read_sfmr_metadata(out)
        assert meta["version"] == 23
        assert meta["annotation_distance_count"] == 5

        reloaded = read_sfmr(out)
        _assert_measurements_identical(reloaded["annotations"], m)
        assert reloaded["content_hash"]["annotations_xxh128"] is not None
        assert (
            reloaded["content_hash"]["content_xxh128"] != plain_hash["content_xxh128"]
        )

        # Re-writing the dict read back produces the exact same content hash.
        out2 = tmp_path / "measured2.sfmr"
        write_sfmr(out2, reloaded)
        assert read_sfmr(out2)["content_hash"] == reloaded["content_hash"]

    def test_fortran_order_and_strided_arrays(
        self, seoul_bull_ground_truth_sfmr, tmp_path
    ):
        data = read_sfmr(seoul_bull_ground_truth_sfmr)
        c_m = _sample_measurements_dict()
        f_m = {
            "distances": c_m["distances"][::-1].copy()[::-1],
            "units": np.repeat(c_m["units"], 2)[::2],
            "image_indexes": np.asfortranarray(c_m["image_indexes"]),
            "endpoints_xy": np.asfortranarray(c_m["endpoints_xy"]),
            "labels": list(c_m["labels"]),
        }
        assert not f_m["distances"].flags["C_CONTIGUOUS"]
        assert not f_m["image_indexes"].flags["C_CONTIGUOUS"]
        assert not f_m["endpoints_xy"].flags["C_CONTIGUOUS"]
        assert not f_m["units"].flags["C_CONTIGUOUS"]

        out_c = tmp_path / "c.sfmr"
        out_f = tmp_path / "f.sfmr"
        data["annotations"] = {"distance": c_m}
        write_sfmr(out_c, data)
        data["annotations"] = {"distance": f_m}
        write_sfmr(out_f, data)

        reloaded_c = read_sfmr(out_c)
        reloaded_f = read_sfmr(out_f)
        _assert_measurements_identical(
            reloaded_f["annotations"], reloaded_c["annotations"]["distance"]
        )
        assert reloaded_f["content_hash"] == reloaded_c["content_hash"]

    def test_type_and_key_errors(self, seoul_bull_ground_truth_sfmr, tmp_path):
        base = read_sfmr(seoul_bull_ground_truth_sfmr)
        out = tmp_path / "bad.sfmr"

        # Non-dict annotations.
        for bad in (123, [], "nope"):
            d = dict(base, annotations=bad)
            with pytest.raises(TypeError, match="annotations must be a dict"):
                write_sfmr(out, d)

        # A non-dict distance kind; a kind that is absent has no key.
        for bad in (None, 123, []):
            d = dict(base, annotations={"distance": bad})
            with pytest.raises(
                TypeError, match=r"annotations\['distance'\] must be a dict"
            ):
                write_sfmr(out, d)

        # An unknown kind, including the distance columns given without their
        # kind, and a dict naming no kind -> ValueError.
        for bad in (
            {"gps": {}},
            {"distance": _sample_measurements_dict(), "gps": {}},
            _sample_measurements_dict(),
        ):
            with pytest.raises(ValueError, match="unexpected kind"):
                write_sfmr(out, dict(base, annotations=bad))
        with pytest.raises(ValueError, match="names no kind"):
            write_sfmr(out, dict(base, annotations={}))

        # Missing required key -> KeyError.
        for key in ("distances", "units", "image_indexes", "endpoints_xy", "labels"):
            m = _sample_measurements_dict()
            del m[key]
            with pytest.raises(KeyError, match=key):
                write_sfmr(out, dict(base, annotations={"distance": m}))

        # Unexpected extra key -> ValueError.
        m = _sample_measurements_dict()
        m["extra"] = 1
        with pytest.raises(ValueError, match="unexpected key"):
            write_sfmr(out, dict(base, annotations={"distance": m}))

        # Wrong dtype or rank or non-array -> TypeError naming the key.
        bad_columns = [
            ("distances", np.array([1.0], dtype=np.float64)),
            ("distances", np.array([[1.0]], dtype=np.float32)),
            ("distances", [1.0]),
            ("units", np.array([0], dtype=np.int32)),
            ("units", np.array([[0]], dtype=np.uint8)),
            ("image_indexes", np.array([[0, 1]], dtype=np.int32)),
            ("image_indexes", np.array([0, 1], dtype=np.uint32)),
            ("endpoints_xy", np.zeros((1, 2, 2), dtype=np.float64)),
            ("endpoints_xy", np.zeros((1, 4), dtype=np.float32)),
            ("labels", "abcde"),
            ("labels", ("a", "b", "c", "d", "e")),
            ("labels", ["ok", 42, "", "", ""]),
        ]
        for key, bad_val in bad_columns:
            m = _sample_measurements_dict()
            m[key] = bad_val
            with pytest.raises(TypeError, match=key):
                write_sfmr(out, dict(base, annotations={"distance": m}))

    def test_format_validation_errors(self, seoul_bull_ground_truth_sfmr, tmp_path):
        base = read_sfmr(seoul_bull_ground_truth_sfmr)
        out = tmp_path / "invalid.sfmr"
        n_img = len(base["image_names"])
        cam = base["cameras"][0]

        # Empty measurements (must be None instead).
        empty_m = {
            "distances": np.zeros(0, dtype=np.float32),
            "units": np.zeros(0, dtype=np.uint8),
            "image_indexes": np.zeros((0, 2), dtype=np.uint32),
            "endpoints_xy": np.zeros((0, 2, 2), dtype=np.float32),
            "labels": [],
        }
        with pytest.raises(ValueError, match="at least one"):
            write_sfmr(out, dict(base, annotations={"distance": empty_m}))

        # A non-positive or infinite distance; NaN is no stated distance.
        for bad_dist in (0.0, -1.0, np.inf):
            m = _sample_measurements_dict()
            m["distances"] = m["distances"].copy()
            m["distances"][0] = bad_dist
            with pytest.raises(ValueError, match="distances"):
                write_sfmr(out, dict(base, annotations={"distance": m}))

        # Out-of-range unit code.
        m = _sample_measurements_dict()
        m["units"] = m["units"].copy()
        m["units"][0] = len(LENGTH_UNIT_NAMES)
        with pytest.raises(ValueError, match="units"):
            write_sfmr(out, dict(base, annotations={"distance": m}))

        # Out-of-range image index.
        m = _sample_measurements_dict()
        m["image_indexes"] = m["image_indexes"].copy()
        m["image_indexes"][0, 1] = n_img
        with pytest.raises(ValueError, match="image_indexes"):
            write_sfmr(out, dict(base, annotations={"distance": m}))

        # Out-of-bounds endpoint coordinate.
        m = _sample_measurements_dict()
        m["endpoints_xy"] = m["endpoints_xy"].copy()
        m["endpoints_xy"][0, 0, 0] = float(cam.width)
        with pytest.raises(ValueError, match="endpoints_xy"):
            write_sfmr(out, dict(base, annotations={"distance": m}))

        # An absent endpoint's index and coordinates that disagree.
        m = _sample_measurements_dict()
        m["endpoints_xy"] = m["endpoints_xy"].copy()
        m["endpoints_xy"][1, 0, 1] = 5.0
        with pytest.raises(ValueError, match="must both be NaN"):
            write_sfmr(out, dict(base, annotations={"distance": m}))
        m = _sample_measurements_dict()
        m["endpoints_xy"] = m["endpoints_xy"].copy()
        m["endpoints_xy"][2, 0] = np.nan
        with pytest.raises(ValueError, match="an absent endpoint, but image_indexes"):
            write_sfmr(out, dict(base, annotations={"distance": m}))

        # A label that breaks the format's rule, or is not Unicode text.
        for label, message in [
            ("", "labels row 0 is .* a label must not be empty"),
            (" \t", "labels row 0 is .* a label must not be empty"),
            ("é" * 513, "labels row 0 is .* at most 512 characters"),
            ("a\0b", "labels row 0 is .* holds U.0000 at index 1"),
            ("a\u2028b", "labels row 0 is .* U.2028 at index 1"),
            ("a\ud800b", r"\['labels'\]\[0\] holds a surrogate"),
        ]:
            m = _sample_measurements_dict()
            m["labels"] = [label] + m["labels"][1:]
            with pytest.raises(ValueError, match=message):
                write_sfmr(out, dict(base, annotations={"distance": m}))

        # Mismatched labels length.
        m = _sample_measurements_dict()
        m["labels"] = m["labels"][:-1]
        with pytest.raises(ValueError, match="labels"):
            write_sfmr(out, dict(base, annotations={"distance": m}))

        # Metadata annotation_distance_count mismatching the distance kind or None.
        bad_meta = dict(base["metadata"], annotation_distance_count=3)
        with pytest.raises(ValueError, match="annotation_distance_count"):
            write_sfmr(out, dict(base, metadata=bad_meta, annotations=None))
        with pytest.raises(ValueError, match="annotation_distance_count"):
            write_sfmr(
                out,
                dict(
                    base,
                    metadata=bad_meta,
                    annotations={"distance": _sample_measurements_dict()},
                ),
            )
        assert not out.exists()


def test_a_digest_column_stores_each_digest_most_significant_byte_first():
    """A `uint128` column holds each XXH128 digest as the 16 bytes of its
    canonical form, most significant byte first, which is what the `xxhash`
    package's `digest()` returns, as `specs/formats/archive-container.md`
    states. Checked on the raw entry of a checked-in file against digests
    computed here, independently of the format crates."""
    import json
    import zipfile
    from compression import zstd

    import xxhash

    with zipfile.ZipFile(SEOUL_BULL_GROUND_TRUTH) as z:
        names = json.loads(zstd.decompress(z.read("images/names.json.zst")))
        column = zstd.decompress(
            z.read(f"images/image_file_hashes.{len(names)}.uint128.zst")
        )
    expected = b"".join(
        xxhash.xxh3_128((SEOUL_BULL_DIR / name).read_bytes()).digest() for name in names
    )
    assert column == expected
    assert read_sfmr(SEOUL_BULL_GROUND_TRUTH)["image_file_hashes"] == [
        expected[i : i + 16] for i in range(0, len(expected), 16)
    ]


def test_an_embedded_patches_file_whose_flag_says_no_keypoints_is_refused(tmp_path):
    """An ``embedded_patches`` file's ``keypoints_xy`` is its observation
    coordinate, so ``has_keypoints_xy`` cannot be ``false`` there: the reader
    refuses such a file, as the verifier reports it."""
    import json

    def flag_false(edited: bytearray) -> None:
        tracks = json.loads(edited)
        assert tracks["has_keypoints_xy"] is True
        tracks["has_keypoints_xy"] = False
        edited[:] = json.dumps(tracks).encode()

    bad = tmp_path / "flagged.sfmr"
    _rewrite_entry(SEOUL_BULL_GROUND_TRUTH, bad, "tracks/metadata.json.zst", flag_false)

    message = 'has_keypoints_xy=false contradicts feature_source "embedded_patches"'
    with pytest.raises(OSError, match=message):
        read_sfmr(bad)
    with pytest.raises(OSError, match=message):
        SfmrReconstruction.load(bad)
    valid, errors = verify_sfmr(bad)
    assert not valid
    assert any(message in e for e in errors), errors


def test_a_second_entry_of_a_defined_stem_is_refused(tmp_path):
    """Each entry the format defines appears once, under the name the metadata
    gives, since no hash covers it under another: a second
    ``tracks/point_indexes`` entry with another count is refused by the reader
    and reported by the verifier as the file's one error, whatever it holds."""
    import re
    import zipfile

    count = read_sfmr_metadata(SEOUL_BULL_GROUND_TRUTH)["observation_count"]
    expected = f"tracks/point_indexes.{count}.uint32.zst"
    name = f"tracks/point_indexes.{count + 1}.uint32.zst"
    bad = tmp_path / "second.sfmr"
    with zipfile.ZipFile(SEOUL_BULL_GROUND_TRUTH) as src:
        assert expected in src.namelist()
        with zipfile.ZipFile(bad, "w") as out:
            for info in src.infolist():
                out.writestr(info, src.read(info.filename))
            out.writestr(name, b"not a zstd frame")

    message = (
        f"{name} is present, and the metadata gives {expected} as the one entry of its "
        "stem (a file holds each entry the format defines at most once, under the name "
        "its metadata gives)"
    )
    for read in (read_sfmr, SfmrReconstruction.load):
        with pytest.raises(OSError, match=re.escape(message)):
            read(bad)
    assert verify_sfmr(bad) == (False, [message])


@pytest.mark.parametrize(
    ("column", "field", "row"),
    [
        ("sensor_quaternions_wxyz", "quaternion", [np.nan, 0, 0, 0]),
        ("sensor_quaternions_wxyz", "quaternion", [2, 0, 0, 0]),
        ("sensor_translations_xyz", "translation", [0, np.inf, 0]),
    ],
)
def test_a_bad_sensor_pose_is_refused_naming_the_sensor(tmp_path, column, field, row):
    """`write_sfmr` and a save of a `clone_with_changes` both refuse it."""
    path = (
        Path(__file__).parents[3]
        / "test-data/images/kerry_park/kerry_park_ground_truth_v01.sfmr"
    )
    data = read_sfmr(path)
    values = data["rig_frame_data"][column].copy()
    values[1] = row
    data["rig_frame_data"][column] = values
    out = tmp_path / "bad.sfmr"
    message = rf"rigs/{column}: sensor 1 \('sensor1' of rig 'rig0'\) {field} is not"
    with pytest.raises(ValueError, match=message):
        write_sfmr(out, data)
    recon = SfmrReconstruction.load(path)
    changed = recon.clone_with_changes(rig_frame_data=data["rig_frame_data"])
    with pytest.raises(ValueError, match=message):
        changed.save(out)
    assert not out.exists()
