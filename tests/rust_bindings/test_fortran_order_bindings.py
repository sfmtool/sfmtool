# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Non-C-contiguous numpy inputs must not be reinterpreted as column-major.

``PyReadonlyArray::as_slice()`` succeeds for Fortran-contiguous arrays as well
as C-contiguous ones, and hands back the raw buffer. Any binding that then
indexes that buffer positionally (``s[i * cols + j]``) or passes it to a kernel
as a flat row-major block silently transposes a 2-D or 3-D input — no error,
just wrong numbers. A ``map_err(… "must be C-contiguous")`` does not catch it,
because F-contiguous arrays pass that check too.

There is a second spelling of the same bug: ``as_array().to_owned()`` preserves
strides whenever the source is contiguous in memory order (which F-contiguous
and reversed input is), producing a non-standard-layout ``Array``. The fix
there is ``.as_array().as_standard_layout().into_owned()``.

The crate-wide ``to_contiguous!`` macro guards the first spelling with
``is_standard_layout()``. This module pins the property at the Python boundary
for the binding families that were carrying either bug, so a future hand-rolled
``as_slice()`` or stride-preserving ``to_owned()`` gets caught here rather than
in someone's reconstruction. The rule is ``specs/python-bindings.md`` § "Array
arguments".

Coverage is not exhaustive over the whole PyO3 surface — it covers the
subsystems that were actually broken, plus the round-trip paths that would
panic.
"""

import numpy as np
import pytest


def _both_orders(a):
    """The same logical array as a C-contiguous and an F-contiguous copy."""
    c = np.ascontiguousarray(a)
    f = np.asfortranarray(a)
    assert np.array_equal(c, f)
    if a.ndim > 1 and min(a.shape[:2]) > 1:
        assert not f.flags["C_CONTIGUOUS"], "test array is degenerate"
    return c, f


class TestSpatialIndexes:
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_kdtree2d_positions(self, dtype):
        from sfmtool.spatial import KdTree2d

        rng = np.random.default_rng(0)
        pos, q = rng.random((16, 2)).astype(dtype), rng.random((5, 2)).astype(dtype)
        c, f = _both_orders(pos)
        np.testing.assert_array_equal(KdTree2d(f).nearest(q), KdTree2d(c).nearest(q))

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_kdtree3d_positions(self, dtype):
        from sfmtool.spatial import KdTree3d

        rng = np.random.default_rng(1)
        pos, q = rng.random((16, 3)).astype(dtype), rng.random((5, 3)).astype(dtype)
        c, f = _both_orders(pos)
        np.testing.assert_array_equal(KdTree3d(f).nearest(q), KdTree3d(c).nearest(q))

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_kdtree2d_queries(self, dtype):
        """The query side too, not just the stored cloud."""
        from sfmtool.spatial import KdTree2d

        rng = np.random.default_rng(8)
        pos = rng.random((16, 2)).astype(dtype)
        queries = rng.random((5, 2)).astype(dtype)
        qc, qf = _both_orders(queries)
        tree = KdTree2d(np.ascontiguousarray(pos))

        np.testing.assert_array_equal(tree.nearest(qf), tree.nearest(qc))
        np.testing.assert_array_equal(tree.nearest_k(qf, k=3), tree.nearest_k(qc, k=3))

    def test_kdforest_descriptors_and_queries(self):
        """Regression: an F-ordered descriptor block silently destroyed matching."""
        from sfmtool.spatial import KdForest

        rng = np.random.default_rng(2)
        desc = rng.integers(0, 256, (64, 8), np.uint8)
        query = rng.integers(0, 256, (5, 8), np.uint8)
        dc, df = _both_orders(desc)
        qc, qf = _both_orders(query)

        expected = KdForest(dc, seed=1).query(qc, k=2)[0]
        np.testing.assert_array_equal(KdForest(df, seed=1).query(qc, k=2)[0], expected)
        np.testing.assert_array_equal(KdForest(dc, seed=1).query(qf, k=2)[0], expected)


class TestOpticalFlow:
    def test_compute_optical_flow_images(self):
        from sfmtool.flow import compute_optical_flow

        rng = np.random.default_rng(3)
        a = rng.integers(0, 256, (48, 64), np.uint8)
        b = rng.integers(0, 256, (48, 64), np.uint8)
        ac, af = _both_orders(a)
        bc, bf = _both_orders(b)

        u_exp, v_exp = compute_optical_flow(ac, bc)
        u_got, v_got = compute_optical_flow(af, bf)
        np.testing.assert_array_equal(u_got, u_exp)
        np.testing.assert_array_equal(v_got, v_exp)

    def test_remap_bilinear_image(self):
        from sfmtool.flow import WarpMap

        rng = np.random.default_rng(4)
        h, w = 24, 32
        wm = WarpMap.from_numpy(
            np.tile(np.arange(w, dtype=np.float32), (h, 1)),
            np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w)),
        )
        for shape in [(h, w, 3), (h, w)]:
            img = rng.integers(0, 256, shape, np.uint8)
            c, f = _both_orders(img)
            np.testing.assert_array_equal(wm.remap_bilinear(f), wm.remap_bilinear(c))


class TestSiftExtraction:
    @pytest.mark.parametrize("shape", [(96, 128), (96, 128, 3)])
    def test_extract_sift_image(self, shape):
        """Regression: an F-ordered image yielded a different keypoint count."""
        from sfmtool.sift import extract_sift

        rng = np.random.default_rng(5)
        img = rng.integers(0, 256, shape, np.uint8)
        c, f = _both_orders(img)

        # (positions, affine_shapes, descriptors) — compare all three; the
        # descriptor block is the one whose corruption actually broke matching.
        pos_c, aff_c, desc_c = extract_sift(c)
        pos_f, aff_f, desc_f = extract_sift(f)
        assert len(pos_c) > 0, "test image produced no keypoints"
        np.testing.assert_array_equal(pos_f, pos_c)
        np.testing.assert_array_equal(aff_f, aff_c)
        np.testing.assert_array_equal(desc_f, desc_c)


class TestSe3Transform:
    def test_apply_to_points_and_matmul(self):
        from sfmtool.geometry import RotQuaternion, Se3Transform

        rng = np.random.default_rng(6)
        t = Se3Transform(RotQuaternion(0.5, 0.5, 0.5, 0.5), [1.0, 2.0, 3.0], 1.3)
        pts = rng.random((7, 3))
        c, f = _both_orders(pts)

        np.testing.assert_array_equal(t.apply_to_points(f), t.apply_to_points(c))
        np.testing.assert_array_equal(np.asarray(t @ f), np.asarray(t @ c))


class TestReconstructionCloneRoundTrip:
    """``clone_with_changes`` + ``save`` with F-ordered array kwargs.

    Regression: these went through ``as_array().to_owned()``, which preserved
    the Fortran strides, and ``sfmtool-sfmr-format``'s writer then did
    ``.as_slice().unwrap()`` on the non-standard-layout array — a
    ``PanicException`` surfacing from a crate the caller never touched.
    """

    def test_fortran_thumbnails_round_trip(self, seoul_bull_workspace, tmp_path):
        from sfmtool.reconstruction import SfmrReconstruction

        recon = SfmrReconstruction.load(seoul_bull_workspace)
        thumbs = np.asarray(recon.thumbnails_y_x_rgb)
        c, f = _both_orders(thumbs)

        out_c = tmp_path / "c.sfmr"
        out_f = tmp_path / "f.sfmr"
        recon.clone_with_changes(thumbnails_y_x_rgb=c).save(out_c, operation="t")
        recon.clone_with_changes(thumbnails_y_x_rgb=f).save(out_f, operation="t")

        np.testing.assert_array_equal(
            np.asarray(SfmrReconstruction.load(out_f).thumbnails_y_x_rgb),
            np.asarray(SfmrReconstruction.load(out_c).thumbnails_y_x_rgb),
        )

    def test_fortran_keypoints_round_trip(self, seoul_bull_workspace, tmp_path):
        from sfmtool.reconstruction import SfmrReconstruction

        # `seoul_bull_workspace` is always feature_source="sift_files", whose
        # `keypoints_xy` is None — embedding patches is what materializes it.
        recon = SfmrReconstruction.load(seoul_bull_workspace).to_embedded_patches(
            normal="mean_viewing", extent_value=5.0
        )
        assert recon.keypoints_xy is not None, "fixture no longer carries keypoints"
        c, f = _both_orders(np.asarray(recon.keypoints_xy))

        out = tmp_path / "kp.sfmr"
        recon.clone_with_changes(keypoints_xy=f).save(out, operation="t")
        np.testing.assert_array_equal(
            np.asarray(SfmrReconstruction.load(out).keypoints_xy), c
        )

    def test_fortran_2d_kwargs_round_trip(self, seoul_bull_workspace, tmp_path):
        """The five `to_contiguous!`-converted 2-D kwargs, which had no test.

        The C- and F-ordered clones travel the same clone + save + load path and
        must agree bit for bit: layout invariance is what this module tests.
        Pose-bit preservation through that path is a separate property, owned
        by `unit_quaternion_preserving`'s Rust tests, so the check against the
        source arrays is loose (1e-15) for the float fields; it still catches a
        bug that transposed both layouts alike.
        """
        from sfmtool.reconstruction import SfmrReconstruction

        recon = SfmrReconstruction.load(seoul_bull_workspace)
        fields = {
            "positions": np.asarray(recon.positions),
            "colors": np.asarray(recon.colors),
            "quaternions_wxyz": np.asarray(recon.quaternions_wxyz),
            "translations": np.asarray(recon.translations),
        }
        f_kwargs = {k: np.asfortranarray(v) for k, v in fields.items()}
        for k, v in f_kwargs.items():
            if min(v.shape[:2]) > 1:
                assert not v.flags["C_CONTIGUOUS"], f"{k} is degenerate"

        out_c = tmp_path / "kw_c.sfmr"
        out_f = tmp_path / "kw_f.sfmr"
        recon.clone_with_changes(
            **{k: np.ascontiguousarray(v) for k, v in fields.items()}
        ).save(out_c, operation="t")
        recon.clone_with_changes(**f_kwargs).save(out_f, operation="t")
        c_back = SfmrReconstruction.load(out_c)
        f_back = SfmrReconstruction.load(out_f)

        for name, source in fields.items():
            from_c = np.asarray(getattr(c_back, name))
            np.testing.assert_array_equal(
                np.asarray(getattr(f_back, name)), from_c, err_msg=name
            )
            if np.issubdtype(source.dtype, np.floating):
                np.testing.assert_allclose(
                    from_c, source, rtol=0, atol=1e-15, err_msg=name
                )
            else:
                np.testing.assert_array_equal(from_c, source, err_msg=name)


class TestPatchSurfaceColumns:
    """``clone_with_changes`` stores the patch surface's three arrays as blocks
    its getters return views of, so an argument kept with its own strides came
    back from the getter in Fortran order or with a negative stride."""

    @staticmethod
    def _surface():
        from sfmtool.fileio import read_sfmr
        from sfmtool.reconstruction import SfmrReconstruction
        from tests.conftest import SEOUL_BULL_DIR, points_with_a_patch_surface

        path = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"
        recon = SfmrReconstruction.load(path)
        measured = points_with_a_patch_surface(read_sfmr(path)) & ~np.asarray(
            recon.point_is_at_infinity
        )
        r = 4
        heights = np.random.default_rng(0).integers(
            -100, 100, size=(recon.point_count, r, r), dtype=np.int8
        )
        heights[~measured] = 0
        observed = measured[np.asarray(recon.track_point_indexes)]
        bits = np.packbits(
            np.ones((len(observed), r * r), dtype=bool), axis=1, bitorder="little"
        )
        bits[observed, 0] = 0xFE
        status = measured.astype(np.uint8)
        return recon, heights, bits, status

    def _check(self, out, heights, bits, status):
        for name, expected in [
            ("patch_height_codes_y_x", heights),
            ("patch_visibility_y_x_bits", bits),
            ("patch_surface_status", status),
        ]:
            got = getattr(out, name)
            np.testing.assert_array_equal(got, expected, err_msg=name)
            assert got.flags["C_CONTIGUOUS"], name

    def test_fortran_heights_and_bits(self):
        recon, heights, bits, status = self._surface()
        out = recon.clone_with_changes(
            patch_height_codes_y_x=np.asfortranarray(heights),
            patch_visibility_y_x_bits=np.asfortranarray(bits),
            patch_surface_status=status,
        )
        self._check(out, heights, bits, status)

    def test_reversed_columns(self):
        recon, heights, bits, status = self._surface()
        out = recon.clone_with_changes(
            patch_height_codes_y_x=heights[::-1].copy()[::-1],
            patch_visibility_y_x_bits=bits[::-1].copy()[::-1],
            patch_surface_status=status[::-1].copy()[::-1],
        )
        self._check(out, heights, bits, status)


class TestNegativeStride:
    """Reversed views: the case the "1-D is exempt" rule got wrong.

    ndarray's `Dimension::is_contiguous` treats a negative stride as contiguous
    (`dim[0] <= 1 || strides[0] == -1`, and the N-D branch compares
    `unsigned_abs()`). So `a[::-1]` survives `to_owned()` with its `-1` stride
    intact and is *not* standard-layout, with no Fortran order involved at any
    point, and at 1-D as readily as at 2-D.
    """

    def test_reversed_1d_field_round_trips(self, seoul_bull_workspace, tmp_path):
        from sfmtool.reconstruction import SfmrReconstruction

        recon = SfmrReconstruction.load(seoul_bull_workspace)
        errors = np.asarray(recon.rms_reprojection_errors)
        reversed_view = errors[::-1]
        assert not reversed_view.flags["C_CONTIGUOUS"]

        out = tmp_path / "rev1d.sfmr"
        recon.clone_with_changes(rms_reprojection_errors=reversed_view).save(
            out, operation="t"
        )
        np.testing.assert_array_equal(
            np.asarray(SfmrReconstruction.load(out).rms_reprojection_errors),
            reversed_view,
        )

    def test_reversed_1d_fields_are_read_in_order(self, seoul_bull_workspace):
        """The other 1-D fields of `clone_with_changes`, each a reversed view."""
        from sfmtool.reconstruction import SfmrReconstruction

        def reversed_view_of(a):
            """`a`'s values, held by a reversed view of a reversed copy."""
            view = np.asarray(a)[::-1].copy()[::-1]
            assert not view.flags["C_CONTIGUOUS"]
            return view

        recon = SfmrReconstruction.load(seoul_bull_workspace)
        n_points = recon.point_count
        n_obs = len(recon.track_image_indexes)
        # Two copies of the one camera, with the first third of the images on
        # the second copy: the indexes are not a palindrome, so reading them
        # in reverse order changes them.
        cameras = recon.cameras
        n_images = recon.image_count
        fields = {
            "camera_indexes": (np.arange(n_images) < n_images // 3).astype(np.uint32),
            "track_image_indexes": recon.track_image_indexes,
            "track_feature_indexes": recon.track_feature_indexes,
            "track_point_indexes": recon.track_point_indexes,
            "normal_confidence": (np.arange(n_points) % 251).astype(np.uint8),
            "observation_confidence": (np.arange(n_obs) % 241).astype(np.uint8),
        }
        out = recon.clone_with_changes(
            cameras=cameras + cameras,
            **{k: reversed_view_of(v) for k, v in fields.items()},
        )
        for key, expected in fields.items():
            np.testing.assert_array_equal(getattr(out, key), expected, err_msg=key)

        # Replacing the tracks derives the counts from them, so the counts are
        # passed in a call of their own.
        counts = recon.observation_counts
        out = recon.clone_with_changes(observation_counts=reversed_view_of(counts))
        np.testing.assert_array_equal(out.observation_counts, counts)

    def test_reversed_2d_thumbnails_round_trip(self, seoul_bull_workspace, tmp_path):
        from sfmtool.reconstruction import SfmrReconstruction

        recon = SfmrReconstruction.load(seoul_bull_workspace)
        thumbs = np.asarray(recon.thumbnails_y_x_rgb)
        reversed_view = thumbs[::-1]
        assert not reversed_view.flags["C_CONTIGUOUS"]

        out = tmp_path / "rev2d.sfmr"
        recon.clone_with_changes(thumbnails_y_x_rgb=reversed_view).save(
            out, operation="t"
        )
        np.testing.assert_array_equal(
            np.asarray(SfmrReconstruction.load(out).thumbnails_y_x_rgb), reversed_view
        )


class TestDescriptorMatching:
    def test_match_candidates_by_descriptor(self):
        """`matching/descriptor.rs` — 3 converted sites, previously untested."""
        from sfmtool.matching import match_candidates_by_descriptor

        rng = np.random.default_rng(9)
        n, k, m = 12, 4, 20
        candidates = rng.integers(0, m, (n, k)).astype(np.uint32)
        in_bounds = np.arange(n, dtype=np.uint32)
        d1 = rng.integers(0, 256, (n, 128)).astype(np.uint8)
        d2 = rng.integers(0, 256, (m, 128)).astype(np.uint8)

        cc, cf = _both_orders(candidates)
        d1c, d1f = _both_orders(d1)
        d2c, d2f = _both_orders(d2)

        expected = match_candidates_by_descriptor(cc, in_bounds, d1c, d2c, 1e9)
        got = match_candidates_by_descriptor(cf, in_bounds, d1f, d2f, 1e9)
        assert len(np.asarray(expected)) > 0, "no matches — test would be vacuous"
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


class TestSphericalAtlas:
    @pytest.mark.parametrize("channels", [1, 3])
    def test_resample_atlas(self, channels):
        from sfmtool.spherical import SphericalTileRig
        from sfmtool import resample_atlas_to_equirect

        rng = np.random.default_rng(7)
        rig = SphericalTileRig(n=80, arc_per_pixel=2 * np.pi / 128, seed=42)
        w, h = rig.atlas_size
        shape = (h, w, channels) if channels > 1 else (h, w)
        atlas = rng.random(shape).astype(np.float32)
        c, f = _both_orders(atlas)

        np.testing.assert_array_equal(
            resample_atlas_to_equirect(rig, f, 64, 32, k=1),
            resample_atlas_to_equirect(rig, c, 64, 32, k=1),
        )


def _reversed_view_of(a):
    """`a`'s values, held by a reversed view of a reversed copy.

    The values must not read the same backwards, or a binding that read the
    buffer in memory order would still give them back.
    """
    a = np.asarray(a)
    assert not np.array_equal(a, a[::-1]), "a palindrome: the test is vacuous"
    view = a[::-1].copy()[::-1]
    assert not view.flags["C_CONTIGUOUS"]
    return view


class TestReversed1dArguments:
    """1-D arguments that bindings read through `as_slice()`, which refuses a
    reversed or strided array, each passed as a reversed view."""

    @staticmethod
    def _cameras(count):
        from sfmtool.geometry import CameraIntrinsics

        return [
            CameraIntrinsics(
                "SIMPLE_PINHOLE",
                640 + 2 * i,
                480,
                {
                    "focal_length": 500.0 + i,
                    "principal_point_x": 320.0 + i,
                    "principal_point_y": 240.0,
                },
            )
            for i in range(count)
        ]

    def test_write_colmap_binary(self, tmp_path):
        from sfmtool.fileio import write_colmap_binary

        # Three images on three cameras, in two rigs: rig 0 has the sensor of
        # image 0, and rig 1 the sensors of images 1 and 2, in one frame.
        arrays = {
            "camera_indexes": np.array([2, 0, 1], np.uint32),
            "track_image_indexes": np.array([0, 1, 2, 0, 2, 1, 2], np.uint32),
            "track_feature_indexes": np.array([0, 0, 0, 1, 1, 2, 2], np.uint32),
            "track_point3d_indexes": np.array([0, 0, 0, 1, 1, 2, 2], np.uint32),
        }
        rig_arrays = {
            "sensor_camera_indexes": np.array([2, 0, 1], np.uint32),
            "rig_indexes": np.array([0, 1], np.uint32),
            "image_sensor_indexes": np.array([0, 1, 2], np.uint32),
            "image_frame_indexes": np.array([0, 1, 1], np.uint32),
        }
        sensor_translations = np.random.default_rng(10).random((3, 3))

        def data(wrap):
            return {
                "cameras": self._cameras(3),
                "image_names": ["a.jpg", "b.jpg", "c.jpg"],
                "quaternions_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
                "translations_xyz": np.arange(9.0).reshape(3, 3),
                "positions_xyz": np.arange(9.0).reshape(3, 3) - 20.0,
                "colors_rgb": np.arange(9, dtype=np.uint8).reshape(3, 3),
                "reprojection_errors": np.array([0.1, 0.2, 0.3], np.float32),
                "keypoints_per_image": [
                    np.random.default_rng(i).random((3, 2)) * 400 for i in range(3)
                ],
                **{k: wrap(v) for k, v in arrays.items()},
                "rig_frame_data": {
                    "rigs_metadata": {
                        "rigs": [
                            {"sensor_count": 1, "sensor_offset": 0},
                            {"sensor_count": 2, "sensor_offset": 1},
                        ]
                    },
                    "sensor_quaternions_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
                    "sensor_translations_xyz": sensor_translations,
                    **{k: wrap(v) for k, v in rig_arrays.items()},
                },
            }

        expected_dir, got_dir = tmp_path / "c", tmp_path / "reversed"
        expected_dir.mkdir()
        got_dir.mkdir()
        write_colmap_binary(expected_dir, data(np.ascontiguousarray))
        write_colmap_binary(got_dir, data(_reversed_view_of))
        names = sorted(p.name for p in expected_dir.iterdir())
        assert "rigs.bin" in names and "frames.bin" in names
        for name in names:
            assert (got_dir / name).read_bytes() == (
                expected_dir / name
            ).read_bytes(), name

    def test_write_colmap_db_camera_indexes(self, tmp_path):
        import sqlite3

        from sfmtool.fileio import write_colmap_db

        camera_indexes = np.array([1, 0, 0], np.uint32)
        path = tmp_path / "db.db"
        write_colmap_db(
            str(path),
            {
                "cameras": self._cameras(2),
                "image_names": ["a.jpg", "b.jpg", "c.jpg"],
                "camera_indexes": _reversed_view_of(camera_indexes),
                "quaternions_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
                "translations_xyz": np.zeros((3, 3)),
                "keypoints_per_image": [np.zeros((1, 2))] * 3,
                "descriptors_per_image": [np.zeros((1, 128), np.uint8)] * 3,
            },
        )
        with sqlite3.connect(path) as db:
            rows = db.execute(
                "SELECT name, camera_id FROM images ORDER BY image_id"
            ).fetchall()
        assert rows == [("a.jpg", 2), ("b.jpg", 1), ("c.jpg", 1)]

    def test_se3_transform_matmul_point(self):
        from sfmtool.geometry import RotQuaternion, Se3Transform

        t = Se3Transform(RotQuaternion(0.5, 0.5, 0.5, 0.5), [1.0, 2.0, 3.0], 1.3)
        point = np.array([1.0, -2.0, 5.0])
        np.testing.assert_array_equal(
            np.asarray(t @ _reversed_view_of(point)), np.asarray(t @ point)
        )

    def test_match_candidates_by_descriptor_in_bounds_idx(self):
        from sfmtool.matching import match_candidates_by_descriptor

        rng = np.random.default_rng(11)
        n, k, m = 12, 4, 20
        candidates = rng.integers(0, m, (n, k)).astype(np.uint32)
        in_bounds = rng.permutation(n).astype(np.uint32)
        d1 = rng.integers(0, 256, (n, 128)).astype(np.uint8)
        d2 = rng.integers(0, 256, (m, 128)).astype(np.uint8)

        expected = match_candidates_by_descriptor(candidates, in_bounds, d1, d2, 1e9)
        got = match_candidates_by_descriptor(
            candidates, _reversed_view_of(in_bounds), d1, d2, 1e9
        )
        assert len(np.asarray(expected)) > 0, "no matches: the test is vacuous"
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))

    @staticmethod
    def _recon():
        from sfmtool.reconstruction import SfmrReconstruction
        from tests.conftest import SEOUL_BULL_GROUND_TRUTH

        return SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)

    def test_select_point_subset_of_tracks(self):
        from sfmtool.reconstruction import select_point_subset_of_tracks

        recon = self._recon()
        rng = np.random.default_rng(12)
        point_indexes = np.asarray(recon.track_point_indexes)
        image_indexes = np.asarray(recon.track_image_indexes)
        rank = rng.random(recon.point_count)
        images = np.arange(recon.image_count) % 3 != 0

        def select(wrap):
            return select_point_subset_of_tracks(
                wrap(point_indexes),
                wrap(image_indexes),
                recon.point_count,
                recon.image_count,
                max_points=recon.point_count // 4,
                order="rank",
                rank=wrap(rank),
                images=wrap(images),
            )

        expected, got = select(np.ascontiguousarray), select(_reversed_view_of)
        assert 0 < expected["points_kept"] < recon.point_count
        assert set(got) == set(expected)
        for key, value in expected.items():
            np.testing.assert_array_equal(got[key], value, err_msg=key)

    def test_reconstruction_masks_and_image_indices(self):
        recon = self._recon()
        rng = np.random.default_rng(13)

        def same(a, b):
            assert a.point_count == b.point_count and a.image_names == b.image_names
            np.testing.assert_array_equal(a.positions_xyzw, b.positions_xyzw)
            np.testing.assert_array_equal(a.track_image_indexes, b.track_image_indexes)

        image_indices = np.array([5, 1, 9, 3, 12], np.uint32)
        same(
            recon.subset_by_image_indices(_reversed_view_of(image_indices)),
            recon.subset_by_image_indices(image_indices),
        )

        mask = rng.random(recon.point_count) < 0.5
        same(
            recon.filter_points_by_mask(_reversed_view_of(mask)),
            recon.filter_points_by_mask(mask),
        )

        subset = recon.select_point_subset(
            max_points=recon.point_count // 3, order="random", seed=1
        )
        keep_point = np.asarray(subset["keep_point"])
        keep_observation = np.asarray(subset["keep_observation"])
        same(
            recon.filter_observations_by_mask(
                _reversed_view_of(keep_point), _reversed_view_of(keep_observation)
            ),
            recon.filter_observations_by_mask(keep_point, keep_observation),
        )
