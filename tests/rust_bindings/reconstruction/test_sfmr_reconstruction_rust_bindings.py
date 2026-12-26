# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the homogeneous-point accessors on the SfmrReconstruction binding."""

import time

import numpy as np
import pytest

from sfmtool.fileio import read_sfmr_content_hash, read_sfmr_metadata
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.patches import PatchCloud
from tests.conftest import SEOUL_BULL_GROUND_TRUTH, without_odd_finite_frames


class TestHomogeneousPointAccessors:
    def test_finite_reconstruction_accessors(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        m = len(recon.positions)
        assert m > 0

        positions = recon.positions
        positions_xyzw = recon.positions_xyzw
        at_infinity = recon.point_is_at_infinity

        assert positions.shape == (m, 3)
        assert positions_xyzw.shape == (m, 4)
        assert at_infinity.shape == (m,)
        assert at_infinity.dtype == bool

        # The fixture triangulates only finite points.
        assert not at_infinity.any()
        assert recon.infinity_point_count == 0
        assert np.array_equal(positions_xyzw[:, 3], np.ones(m))
        assert np.array_equal(positions_xyzw[:, :3], positions)

    def test_clone_with_changes_homogeneous_positions(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        positions_xyzw = recon.positions_xyzw.copy()
        assert len(positions_xyzw) >= 2

        # Turn the first point into a point at infinity: direction (0, 0, 2),
        # w = 0. clone_with_changes must normalise the direction to unit length.
        positions_xyzw[0] = [0.0, 0.0, 2.0, 0.0]
        clone = recon.clone_with_changes(positions=positions_xyzw)

        at_infinity = clone.point_is_at_infinity
        assert at_infinity[0]
        assert not at_infinity[1:].any()
        assert clone.infinity_point_count == 1
        assert clone.infinity_point_count == int(at_infinity.sum())

        assert clone.positions_xyzw[0, 3] == 0.0
        np.testing.assert_allclose(clone.positions[0], [0.0, 0.0, 1.0])

    def test_clone_with_changes_rejects_all_zero_homogeneous_coordinate(
        self, seoul_bull_sfmr_only
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        positions_xyzw = recon.positions_xyzw.copy()
        assert len(positions_xyzw) > 0
        # (0, 0, 0, 0) is no point at all: w = 0 with a zero direction.
        positions_xyzw[0] = [0.0, 0.0, 0.0, 0.0]

        with pytest.raises(ValueError, match="all-zero homogeneous coordinate"):
            recon.clone_with_changes(positions=positions_xyzw)

    def test_clone_with_changes_euclidean_positions_stay_finite(
        self, seoul_bull_sfmr_only
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        # An (N, 3) Euclidean array keeps every point finite (w = 1).
        clone = recon.clone_with_changes(positions=recon.positions)
        assert not clone.point_is_at_infinity.any()
        assert np.array_equal(clone.positions_xyzw[:, 3], np.ones(len(clone.positions)))


def _world_to_camera(quaternion_wxyz) -> np.ndarray:
    """The world-to-camera rotation matrix of a stored WXYZ quaternion."""
    w, x, y, z = (float(c) for c in quaternion_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _observed_far_away(recon: SfmrReconstruction, idx: int) -> SfmrReconstruction:
    """``recon`` with point ``idx`` moved a million units out along the
    direction it is seen in, and its keypoints moved to where it projects from
    there: its rays are parallel to far below any noise."""
    quats = np.asarray(recon.quaternions_wxyz, dtype=np.float64)
    trans = np.asarray(recon.translations, dtype=np.float64)
    centers = np.array(
        [-_world_to_camera(q).T @ t for q, t in zip(quats, trans)], dtype=np.float64
    )
    rows = np.flatnonzero(np.asarray(recon.track_point_indexes) == idx)
    images = np.asarray(recon.track_image_indexes)[rows]
    observers = centers[images].mean(axis=0)
    point = np.asarray(recon.positions, dtype=np.float64)[idx]
    far = observers + 1.0e6 * (point - observers) / np.linalg.norm(point - observers)

    keypoints = np.asarray(recon.keypoints_xy, dtype=np.float32).copy()
    cameras = recon.cameras
    camera_indexes = np.asarray(recon.camera_indexes)
    for row, image in zip(rows, images):
        p_cam = _world_to_camera(quats[image]) @ far + trans[image]
        keypoints[row] = cameras[int(camera_indexes[image])].ray_to_pixel(
            p_cam.tolist()
        )
    positions = np.asarray(recon.positions_xyzw, dtype=np.float64).copy()
    positions[idx] = np.append(far, 1.0)
    return recon.clone_with_changes(positions=positions, keypoints_xy=keypoints)


class TestInfinityConversions:
    def test_classify_preserves_point_count(self, seoul_bull_ground_truth_sfmr):
        recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        classified, summary = recon.classify_points_at_infinity()
        # Reclassification never adds or drops points or observations.
        assert classified.point_count == recon.point_count
        assert classified.observation_count == recon.observation_count
        assert classified.infinity_point_count == int(
            classified.point_is_at_infinity.sum()
        )
        # The ground truth agrees with the test at its measured noise level.
        assert summary["sigma_px"] == pytest.approx(recon.reprojection_noise_px())
        assert summary["noise"]["outlier_count"] == 4
        assert (summary["promoted"], summary["demoted"]) == (0, 0)
        assert summary["kept"] + summary["unscored"] == recon.point_count

    def test_classify_demotes_a_point_seen_far_away(self, seoul_bull_ground_truth_sfmr):
        recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        finite = ~np.asarray(recon.point_is_at_infinity)
        counts = np.asarray(recon.observation_counts)
        idx = int(np.argmax(np.where(finite, counts, 0)))
        far = _observed_far_away(recon, idx)

        classified, summary = far.classify_points_at_infinity()
        assert classified.point_is_at_infinity[idx]
        assert summary["demoted"] == 1
        assert classified.infinity_point_count == int(
            classified.point_is_at_infinity.sum()
        )
        # A point at infinity stores a unit-length direction: its scored bearing.
        np.testing.assert_allclose(
            np.linalg.norm(classified.positions[idx]), 1.0, atol=1e-9
        )
        scored = far.point_or_bearing_scores(
            point_indexes=[idx], sigma_px=summary["sigma_px"]
        )
        np.testing.assert_allclose(
            classified.positions[idx], scored["bearing"][0], atol=1e-12
        )

    def test_classify_sigma_is_monotone(self, seoul_bull_ground_truth_sfmr):
        recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        # A larger noise level can only call more points bearings.
        strict, _ = recon.classify_points_at_infinity(sigma_px=0.01)
        loose, summary = recon.classify_points_at_infinity(sigma_px=1.0e4)
        assert summary["sigma_px"] == 1.0e4
        assert summary["noise"] is None
        assert loose.point_is_at_infinity.sum() >= strict.point_is_at_infinity.sum()
        assert strict.infinity_point_count == int(strict.point_is_at_infinity.sum())
        assert loose.infinity_point_count == int(loose.point_is_at_infinity.sum())

    def test_classify_rejects_a_bad_sigma(self, seoul_bull_ground_truth_sfmr):
        recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        for sigma in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                recon.classify_points_at_infinity(sigma_px=sigma)

    def test_classify_needs_the_pixels(self, seoul_bull_v16_without_keypoints):
        # A sift_files reconstruction without its .sift files or its inline
        # keypoints has no pixels to decide on.
        bare = SfmrReconstruction.load(seoul_bull_v16_without_keypoints)
        assert bare.keypoints_xy is None
        with pytest.raises(OSError):
            bare.classify_points_at_infinity()

    def test_classify_without_finite_points_changes_nothing(
        self, seoul_bull_ground_truth_sfmr
    ):
        recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
        xyzw = np.asarray(recon.positions_xyzw, dtype=np.float64).copy()
        xyzw[:, :3] /= np.linalg.norm(xyzw[:, :3], axis=1)[:, None]
        xyzw[:, 3] = 0.0
        bearings = recon.clone_with_changes(positions=xyzw)
        classified, summary = bearings.classify_points_at_infinity()
        assert summary["sigma_px"] is None
        assert summary["promoted"] == summary["demoted"] == 0
        np.testing.assert_array_equal(
            classified.positions_xyzw, bearings.positions_xyzw
        )

    def test_materialize_makes_every_point_finite(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        positions = recon.positions_xyzw.copy()
        n_infinity = min(5, len(positions))
        for i in range(n_infinity):
            positions[i] = [0.0, 0.0, 1.0, 0.0]
        recon = recon.clone_with_changes(positions=positions)
        assert recon.point_is_at_infinity[:n_infinity].all()
        # clone_with_changes rebuilds the cache: it counts the new w=0 points.
        assert recon.infinity_point_count == n_infinity

        materialized = recon.materialize_points_at_infinity()
        assert not materialized.point_is_at_infinity.any()
        assert materialized.point_count == recon.point_count
        assert np.all(np.isfinite(materialized.positions))
        assert materialized.infinity_point_count == 0

    def test_materialize_leaves_finite_points_unchanged(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        # No points at infinity — materialise is a no-op on the positions.
        materialized = recon.materialize_points_at_infinity()
        np.testing.assert_array_equal(materialized.positions, recon.positions)
        assert materialized.infinity_point_count == 0


class TestWorldSpaceUnit:
    def test_reads_the_stored_unit(self, seoul_bull_sfmr_only):
        # The fixture is built at the ground truth's poses and keeps its metres.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        assert recon.world_space_unit == "m"

    def test_absent_unit_is_none(self, seoul_bull_sfmr_only, tmp_path):
        # A reconstruction in arbitrary units stores no unit and reads as None.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        unitless = recon.clone_with_changes(world_space_unit=None)

        out_path = tmp_path / "unitless.sfmr"
        unitless.save(out_path)

        reloaded = SfmrReconstruction.load(out_path)
        assert reloaded.world_space_unit is None

    def test_clone_sets_and_clears_unit(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)

        scaled = recon.clone_with_changes(world_space_unit="mm")
        assert scaled.world_space_unit == "mm"
        # The original is untouched.
        assert recon.world_space_unit == "m"

        cleared = scaled.clone_with_changes(world_space_unit=None)
        assert cleared.world_space_unit is None

    def test_unit_survives_save_load_roundtrip(self, seoul_bull_sfmr_only, tmp_path):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        scaled = recon.clone_with_changes(world_space_unit="mm")

        out_path = tmp_path / "scaled.sfmr"
        scaled.save(out_path)

        reloaded = SfmrReconstruction.load(out_path)
        assert reloaded.world_space_unit == "mm"


class TestOptionalNormals:
    def test_default_has_normals(self, seoul_bull_sfmr_only):
        # A reconstruction built from its tracks carries (auto-computed) normals.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        assert recon.has_normals is True

    def test_clear_normals_round_trips(self, seoul_bull_sfmr_only, tmp_path):
        import numpy as np

        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)

        # Opt out of normals entirely.
        no_normals = recon.clone_with_changes(normals=None)
        assert no_normals.has_normals is False
        # The original is untouched.
        assert recon.has_normals is True
        # `normals` is still a valid (all-zero) array.
        n = np.asarray(no_normals.normals)
        assert n.shape == (no_normals.point_count, 3)
        assert not n.any()

        # Absence survives a save/load round trip.
        out_path = tmp_path / "no_normals.sfmr"
        no_normals.save(out_path)
        reloaded = SfmrReconstruction.load(out_path)
        assert reloaded.has_normals is False
        assert not np.asarray(reloaded.normals).any()

        # The normals_xyz entry is absent from the archive.
        import zipfile

        with zipfile.ZipFile(out_path) as zf:
            names = zf.namelist()
        assert not any("normals_xyz" in n for n in names)

    def test_set_normals_marks_present(self, seoul_bull_sfmr_only):
        import numpy as np

        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        cleared = recon.clone_with_changes(normals=None)
        assert cleared.has_normals is False

        # Re-supplying normals marks them present again.
        normals = np.zeros((cleared.point_count, 3), dtype=np.float32)
        normals[:, 2] = 1.0
        restored = cleared.clone_with_changes(normals=normals)
        assert restored.has_normals is True
        np.testing.assert_allclose(np.asarray(restored.normals), normals)


class TestNormalConfidence:
    """The optional per-point `points3d/normal_confidence` column."""

    def test_absent_on_a_legacy_artifact(self, seoul_bull_sfmr_only):
        # A file written before the section existed carries no confidence
        # information at all — which is not the same as "all confident".
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        assert recon.normal_confidence is None

    def test_clone_save_load_round_trip(self, seoul_bull_sfmr_only, tmp_path):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        n = recon.point_count

        # Current writers emit only the two ends of the scale.
        confidence = np.full(n, 255, dtype=np.uint8)
        confidence[::3] = 0
        with_confidence = recon.clone_with_changes(normal_confidence=confidence)

        got = with_confidence.normal_confidence
        assert got is not None
        assert got.dtype == np.uint8
        assert got.shape == (n,)
        np.testing.assert_array_equal(got, confidence)
        # The original is untouched.
        assert recon.normal_confidence is None

        out_path = tmp_path / "confidence.sfmr"
        with_confidence.save(out_path)
        reloaded = SfmrReconstruction.load(out_path)
        np.testing.assert_array_equal(reloaded.normal_confidence, confidence)
        assert set(np.unique(np.asarray(reloaded.normal_confidence))) == {0, 255}

        import zipfile

        with zipfile.ZipFile(out_path) as zf:
            names = zf.namelist()
        assert any(n.startswith("points3d/normal_confidence.") for n in names)

    def test_none_clears_the_column(self, seoul_bull_sfmr_only, tmp_path):
        # `None` drops the column outright, matching the `normals=None` idiom;
        # omitting the kwarg preserves whatever the source carried.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        confidence = np.full(recon.point_count, 255, dtype=np.uint8)
        with_confidence = recon.clone_with_changes(normal_confidence=confidence)

        preserved = with_confidence.clone_with_changes(world_space_unit="mm")
        np.testing.assert_array_equal(preserved.normal_confidence, confidence)

        cleared = with_confidence.clone_with_changes(normal_confidence=None)
        assert cleared.normal_confidence is None

        out_path = tmp_path / "cleared.sfmr"
        cleared.save(out_path)
        reloaded = SfmrReconstruction.load(out_path)
        assert reloaded.normal_confidence is None
        import zipfile

        with zipfile.ZipFile(out_path) as zf:
            names = zf.namelist()
        assert not any("normal_confidence" in n for n in names)

    def test_wrong_dtype_rejected(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        bad = np.zeros(recon.point_count, dtype=np.float32)
        with pytest.raises(TypeError, match="normal_confidence"):
            recon.clone_with_changes(normal_confidence=bad)

    def test_wrong_length_rejected(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        bad = np.zeros(recon.point_count - 1, dtype=np.uint8)
        with pytest.raises(ValueError, match="must match point count"):
            recon.clone_with_changes(normal_confidence=bad)


class TestObservationConfidence:
    """The optional per-observation `tracks/observation_confidence` column."""

    def test_absent_on_a_legacy_artifact(self, seoul_bull_sfmr_only):
        # A file written before the section existed carries no confidence
        # information at all — which is not the same as "every observation is
        # sharp".
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        assert recon.observation_confidence is None

    def test_clone_save_load_round_trip(self, seoul_bull_sfmr_only, tmp_path):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        m = len(np.asarray(recon.track_point_indexes))

        # `0` is the reserved "no data-derived support" code; measured values
        # live in 1..255, so a realistic column mixes the two.
        confidence = np.linspace(1, 255, m).astype(np.uint8)
        confidence[::7] = 0
        with_confidence = recon.clone_with_changes(observation_confidence=confidence)

        got = with_confidence.observation_confidence
        assert got is not None
        assert got.dtype == np.uint8
        assert got.shape == (m,)
        np.testing.assert_array_equal(got, confidence)
        # The original is untouched.
        assert recon.observation_confidence is None

        out_path = tmp_path / "obs_confidence.sfmr"
        with_confidence.save(out_path)
        reloaded = SfmrReconstruction.load(out_path)
        np.testing.assert_array_equal(reloaded.observation_confidence, confidence)

        import zipfile

        with zipfile.ZipFile(out_path) as zf:
            names = zf.namelist()
        assert any(n.startswith("tracks/observation_confidence.") for n in names)

    def test_none_clears_the_column(self, seoul_bull_sfmr_only, tmp_path):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        m = len(np.asarray(recon.track_point_indexes))
        confidence = np.full(m, 200, dtype=np.uint8)
        with_confidence = recon.clone_with_changes(observation_confidence=confidence)

        preserved = with_confidence.clone_with_changes(world_space_unit="mm")
        np.testing.assert_array_equal(preserved.observation_confidence, confidence)

        cleared = with_confidence.clone_with_changes(observation_confidence=None)
        assert cleared.observation_confidence is None

        out_path = tmp_path / "cleared_obs.sfmr"
        cleared.save(out_path)
        reloaded = SfmrReconstruction.load(out_path)
        assert reloaded.observation_confidence is None
        import zipfile

        with zipfile.ZipFile(out_path) as zf:
            names = zf.namelist()
        assert not any("observation_confidence" in n for n in names)

    def test_wrong_dtype_rejected(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        m = len(np.asarray(recon.track_point_indexes))
        with pytest.raises(TypeError, match="observation_confidence"):
            recon.clone_with_changes(
                observation_confidence=np.zeros(m, dtype=np.float32)
            )

    def test_wrong_length_rejected(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        m = len(np.asarray(recon.track_point_indexes))
        with pytest.raises(ValueError, match="must match observation count"):
            recon.clone_with_changes(
                observation_confidence=np.zeros(m - 1, dtype=np.uint8)
            )

    def test_point_filter_selects_observation_rows_not_point_rows(
        self, seoul_bull_sfmr_only
    ):
        # The column is per OBSERVATION, so a point cull must take the rows of
        # the culled points' observations — not the point-indexed selection the
        # per-point columns take.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        ti = np.asarray(recon.track_point_indexes).astype(np.int64)
        m = len(ti)
        confidence = (np.arange(m) % 254 + 1).astype(np.uint8)
        with_confidence = recon.clone_with_changes(observation_confidence=confidence)

        keep = np.zeros(recon.point_count, dtype=bool)
        keep[::2] = True
        filtered = with_confidence.filter_points_by_mask(np.ascontiguousarray(keep))

        expected = confidence[keep[ti]]
        got = np.asarray(filtered.observation_confidence)
        assert len(got) == len(np.asarray(filtered.track_point_indexes))
        np.testing.assert_array_equal(got, expected)


class TestEmbeddedPatches:
    """Format v4 embedded_patches: read accessors and the clone path."""

    def test_sift_files_defaults(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        assert recon.feature_source == "sift_files"
        # Every writer stores the inline copy of the observation pixels.
        n_obs = int(np.asarray(recon.track_image_indexes).shape[0])
        assert np.asarray(recon.keypoints_xy).shape == (n_obs, 2)
        assert recon.image_file_hashes is None

    def test_clone_to_embedded_round_trips(self, seoul_bull_sfmr_only, tmp_path):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        n_obs = int(np.asarray(recon.track_image_indexes).shape[0])
        n_img = len(recon.image_names)

        keypoints = np.arange(n_obs * 2, dtype=np.float32).reshape(n_obs, 2)
        # Keep keypoints inside the image bounds so the format's read/verify
        # validation accepts them.
        cam = recon.cameras[0]
        keypoints[:, 0] %= cam.width
        keypoints[:, 1] %= cam.height
        img_hashes = [bytes([i % 256] * 16) for i in range(n_img)]

        # An embedded_patches file requires a per-point patch frame; attach a
        # synthetic one (one patch per point) so the v4 writer accepts it.
        n_pts = recon.point_count
        u = np.tile([0.1, 0.0, 0.0], (n_pts, 1)).astype(np.float32)
        v = np.tile([0.0, 0.1, 0.0], (n_pts, 1)).astype(np.float32)
        cloud = PatchCloud.from_halfvec_arrays(
            u, v, np.asarray(recon.positions_xyzw, dtype=np.float64)
        )

        embedded = recon.clone_with_changes(
            feature_source="embedded_patches",
            keypoints_xy=keypoints,
            image_file_hashes=img_hashes,
            patches=cloud,
        )
        assert embedded.feature_source == "embedded_patches"
        np.testing.assert_array_equal(np.asarray(embedded.keypoints_xy), keypoints)
        assert embedded.image_file_hashes == img_hashes

        # Survives a save / load through the v4 format.
        out = tmp_path / "embedded.sfmr"
        embedded.save(out)
        reloaded = SfmrReconstruction.load(out)
        assert reloaded.feature_source == "embedded_patches"
        np.testing.assert_array_equal(np.asarray(reloaded.keypoints_xy), keypoints)
        assert reloaded.image_file_hashes == img_hashes

    def test_clone_keypoints_wrong_length_rejected(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        bad = np.zeros((3, 2), dtype=np.float32)  # not observation_count rows
        with pytest.raises(ValueError, match="observation count"):
            recon.clone_with_changes(keypoints_xy=bad)

    def _make_embedded(self, recon):
        """Clone `recon` (a sift_files recon) into an embedded_patches one."""
        n_obs = int(np.asarray(recon.track_image_indexes).shape[0])
        n_img = len(recon.image_names)
        keypoints = np.zeros((n_obs, 2), dtype=np.float32)
        img_hashes = [bytes([i % 256] * 16) for i in range(n_img)]
        return recon.clone_with_changes(
            feature_source="embedded_patches",
            keypoints_xy=keypoints,
            image_file_hashes=img_hashes,
        )

    def test_embedded_sift_only_getters_are_none(self, seoul_bull_sfmr_only):
        # The sift_files-only columns report None (not an empty array) in
        # embedded mode, matching keypoints_xy/image_file_hashes in sift mode.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        # sift_files mode: these are present, the embedded ones are None.
        assert recon.track_feature_indexes is not None
        assert recon.feature_tool_hashes is not None
        assert recon.sift_content_hashes is not None

        embedded = self._make_embedded(recon)
        assert embedded.track_feature_indexes is None
        assert embedded.feature_tool_hashes is None
        assert embedded.sift_content_hashes is None
        assert embedded.image_file_hashes is not None
        assert embedded.keypoints_xy is not None

    def test_clone_embedded_to_sift_files_rejected(self, seoul_bull_sfmr_only):
        # Embedded → sift_files has no source for per-observation feature
        # indices, so the conversion is refused.
        embedded = self._make_embedded(SfmrReconstruction.load(seoul_bull_sfmr_only))
        n_img = len(embedded.image_names)
        hashes = [bytes(16) for _ in range(n_img)]
        with pytest.raises(
            ValueError, match="converting to sift_files is not supported"
        ):
            embedded.clone_with_changes(
                feature_source="sift_files",
                feature_tool_hashes=hashes,
                sift_content_hashes=hashes,
            )

    def test_clone_to_embedded_requires_image_file_hashes(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        n_obs = int(np.asarray(recon.track_image_indexes).shape[0])
        keypoints = np.zeros((n_obs, 2), dtype=np.float32)
        with pytest.raises(
            ValueError, match="embedded_patches requires image_file_hashes"
        ):
            recon.clone_with_changes(
                feature_source="embedded_patches",
                keypoints_xy=keypoints,
            )

    def test_clone_unknown_feature_source_rejected(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        with pytest.raises(ValueError, match="unknown feature_source"):
            recon.clone_with_changes(feature_source="bogus")

    def test_clone_embedded_track_replacement_without_keypoints_rejected(
        self, seoul_bull_sfmr_only
    ):
        # Replacing the tracks of an embedded recon changes the observation
        # count; without a matching keypoints_xy the columns would desync, so
        # the final validation must reject it.
        embedded = self._make_embedded(SfmrReconstruction.load(seoul_bull_sfmr_only))
        n_new = int(np.asarray(embedded.track_image_indexes).shape[0]) + 2
        img_idx = np.zeros(n_new, dtype=np.uint32)
        feat_idx = np.zeros(n_new, dtype=np.uint32)
        pt_ids = np.zeros(n_new, dtype=np.uint32)
        with pytest.raises(ValueError, match="keypoints_xy"):
            embedded.clone_with_changes(
                track_image_indexes=img_idx,
                track_feature_indexes=feat_idx,
                track_point_indexes=pt_ids,
            )

    def test_clone_embedded_track_and_keypoints_replacement_to_new_size(
        self, seoul_bull_sfmr_only
    ):
        # Replacing tracks AND keypoints together to a new observation count is
        # accepted: the keypoint row count is validated against the *new* track
        # count, not the old one.
        embedded = self._make_embedded(SfmrReconstruction.load(seoul_bull_sfmr_only))
        n_new = int(np.asarray(embedded.track_image_indexes).shape[0]) + 2
        img_idx = np.zeros(n_new, dtype=np.uint32)
        feat_idx = np.zeros(n_new, dtype=np.uint32)
        pt_ids = np.zeros(n_new, dtype=np.uint32)
        keypoints = np.zeros((n_new, 2), dtype=np.float32)
        out = embedded.clone_with_changes(
            track_image_indexes=img_idx,
            track_feature_indexes=feat_idx,
            track_point_indexes=pt_ids,
            keypoints_xy=keypoints,
        )
        assert out.feature_source == "embedded_patches"
        assert np.asarray(out.keypoints_xy).shape == (n_new, 2)

    def test_clone_track_replacement_recomputes_observation_counts(
        self, seoul_bull_sfmr_only
    ):
        # Replacing tracks recomputes observation_counts from the new tracks
        # (grouped by point) instead of leaving the old per-point counts stale.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        # Point 0 gets 3 observations, point 1 gets 1; all later points get 0.
        img_idx = np.array([0, 1, 2, 0], dtype=np.uint32)
        feat_idx = np.array([0, 1, 2, 3], dtype=np.uint32)
        pt_ids = np.array([0, 0, 0, 1], dtype=np.uint32)
        out = recon.clone_with_changes(
            track_image_indexes=img_idx,
            track_feature_indexes=feat_idx,
            track_point_indexes=pt_ids,
        )
        counts = np.asarray(out.observation_counts)
        assert counts.shape[0] == recon.point_count  # one entry per point
        assert counts[0] == 3
        assert counts[1] == 1
        assert counts[2:].sum() == 0
        assert int(counts.sum()) == out.observation_count == 4

    def test_clone_track_replacement_rejects_out_of_range_point(
        self, seoul_bull_sfmr_only
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        bad_pt = recon.point_count  # one past the last valid point index
        img_idx = np.array([0], dtype=np.uint32)
        feat_idx = np.array([0], dtype=np.uint32)
        pt_ids = np.array([bad_pt], dtype=np.uint32)
        with pytest.raises(ValueError, match="out of range"):
            recon.clone_with_changes(
                track_image_indexes=img_idx,
                track_feature_indexes=feat_idx,
                track_point_indexes=pt_ids,
            )

    def test_clone_track_replacement_rejects_out_of_range_image(
        self, seoul_bull_sfmr_only
    ):
        # A row naming an image past the table is refused with a ValueError,
        # in both observation modes, rather than panicking where the per-image
        # maps are rebuilt from the rows.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        n_img = len(recon.image_names)
        for value in (recon, self._make_embedded(recon)):
            img_idx = np.ascontiguousarray(value.track_image_indexes).copy()
            img_idx[2] = n_img
            changes = dict(
                track_image_indexes=img_idx,
                track_feature_indexes=np.zeros(len(img_idx), dtype=np.uint32),
                track_point_indexes=np.ascontiguousarray(value.track_point_indexes),
            )
            if value.feature_source == "embedded_patches":
                changes["keypoints_xy"] = np.ascontiguousarray(value.keypoints_xy)
            with pytest.raises(
                ValueError,
                match=rf"track row 2: image index {n_img} out of range for "
                rf"{n_img} images",
            ):
                value.clone_with_changes(**changes)

    def test_clone_shorter_image_names_rejects_tracks_on_a_dropped_image(
        self, seoul_bull_sfmr_only
    ):
        # Kept tracks that observe the last image cannot outlive dropping it.
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        names = list(recon.image_names)
        with pytest.raises(ValueError, match="out of range for"):
            recon.clone_with_changes(image_names=names[:-1])

    def test_clone_and_from_data_refuse_a_repeated_image_name(
        self, seoul_bull_sfmr_only
    ):
        # An image appears in a reconstruction once, as in a `.sfmr` file.
        from sfmtool.fileio import read_sfmr

        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        names = list(recon.image_names)
        names[2] = names[0]
        repeat = f'image name 2 "{names[0]}" repeats image name 0'
        with pytest.raises(ValueError, match=repeat):
            recon.clone_with_changes(image_names=names)
        # Growing the image list by poses alone leaves the new images without
        # names, which would be one name repeated.
        quaternions = np.asarray(recon.quaternions_wxyz)
        with pytest.raises(ValueError, match="repeats image name"):
            recon.clone_with_changes(
                quaternions_wxyz=np.concatenate([quaternions, quaternions[:2]])
            )

        data = read_sfmr(seoul_bull_sfmr_only)
        data["image_names"] = names
        with pytest.raises(ValueError, match=repeat):
            SfmrReconstruction.from_data(seoul_bull_sfmr_only.parent, data)

    def test_clone_multipoint_track_replacement_survives_round_trip(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        # End-to-end: replace the points and tracks with a multi-point,
        # point-grouped layout, then save and reload. The recomputed
        # observation_counts must drive offsets that keep the tracks consistent
        # across the format round trip. (Also exercises the points-resize +
        # track-replacement interaction: the point-index bound is the new count.)
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        # Three points (the format requires every point to be observed) with
        # 2/3/1 observations, grouped contiguously by point.
        positions = np.array(
            [[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]], dtype=np.float64
        )
        img_idx = np.array([0, 1, 0, 1, 2, 0], dtype=np.uint32)
        feat_idx = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint32)
        pt_ids = np.array([0, 0, 1, 1, 1, 2], dtype=np.uint32)
        # The workspace holds no `.sift` files to read the new observations'
        # pixels from, and a `.sfmr` file stores them, so they come along.
        keypoints = np.array(
            [
                [10.5, 20.5],
                [11.5, 21.5],
                [12.5, 22.5],
                [13.5, 23.5],
                [14.5, 24.5],
                [15.5, 25.5],
            ],
            dtype=np.float32,
        )
        out = recon.clone_with_changes(
            positions=positions,
            track_image_indexes=img_idx,
            track_feature_indexes=feat_idx,
            track_point_indexes=pt_ids,
            keypoints_xy=keypoints,
        )
        assert out.point_count == 3
        counts = np.asarray(out.observation_counts)
        assert counts.shape[0] == 3
        assert counts[0] == 2
        assert counts[1] == 3
        assert counts[2] == 1

        path = tmp_path / "regrouped.sfmr"
        out.save(path)
        reloaded = SfmrReconstruction.load(path)
        np.testing.assert_array_equal(np.asarray(reloaded.observation_counts), counts)
        np.testing.assert_array_equal(np.asarray(reloaded.track_point_indexes), pt_ids)
        np.testing.assert_array_equal(np.asarray(reloaded.track_image_indexes), img_idx)
        np.testing.assert_array_equal(np.asarray(reloaded.keypoints_xy), keypoints)


class TestSiftFilesInlineKeypoints:
    """A ``sift_files`` reconstruction may carry the optional inline
    ``keypoints_xy`` column, and it is what consumers read."""

    @staticmethod
    def _in_bounds_keypoints(recon):
        """``observation_count`` distinct coordinates inside every camera."""
        n_obs = int(np.asarray(recon.track_image_indexes).shape[0])
        width = min(c.width for c in recon.cameras)
        height = min(c.height for c in recon.cameras)
        keypoints = np.arange(n_obs * 2, dtype=np.float32).reshape(n_obs, 2)
        keypoints[:, 0] %= width
        keypoints[:, 1] %= height
        return keypoints

    def test_from_data_save_load_keeps_the_column(self, seoul_bull_sfmr_only, tmp_path):
        from sfmtool.fileio import read_sfmr

        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        keypoints = self._in_bounds_keypoints(recon)
        workspace_dir = seoul_bull_sfmr_only.parent

        data = read_sfmr(seoul_bull_sfmr_only)
        del data["keypoints_xy"]
        # This fixture copies the `.sfmr` alone, so nothing can resolve a
        # `.sift`: without the inline column `from_data` cannot recompute the
        # point errors at all.
        with pytest.raises(OSError):
            SfmrReconstruction.from_data(workspace_dir, data)

        data = read_sfmr(seoul_bull_sfmr_only)
        data["keypoints_xy"] = keypoints
        built = SfmrReconstruction.from_data(workspace_dir, data)
        assert built.feature_source == "sift_files"
        np.testing.assert_array_equal(np.asarray(built.keypoints_xy), keypoints)

        out = tmp_path / "inline.sfmr"
        built.save(out)
        reloaded = SfmrReconstruction.load(out)
        assert reloaded.feature_source == "sift_files"
        np.testing.assert_array_equal(np.asarray(reloaded.keypoints_xy), keypoints)
        # The `.sift` link is untouched by the inline copy.
        np.testing.assert_array_equal(
            np.asarray(reloaded.track_feature_indexes),
            np.asarray(recon.track_feature_indexes),
        )
        assert reloaded.image_file_hashes is None

    def test_clone_with_changes_sets_the_column_in_sift_files_mode(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        keypoints = self._in_bounds_keypoints(recon)

        out = recon.clone_with_changes(keypoints_xy=keypoints)
        assert out.feature_source == "sift_files"
        np.testing.assert_array_equal(np.asarray(out.keypoints_xy), keypoints)

        path = tmp_path / "cloned.sfmr"
        out.save(path)
        reloaded = SfmrReconstruction.load(path)
        np.testing.assert_array_equal(np.asarray(reloaded.keypoints_xy), keypoints)

    def test_point_filter_selects_the_inline_rows_in_lockstep(
        self, seoul_bull_sfmr_only
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        keypoints = self._in_bounds_keypoints(recon)
        inline = recon.clone_with_changes(keypoints_xy=keypoints)

        mask = np.zeros(inline.point_count, dtype=bool)
        mask[::3] = True
        filtered = inline.filter_points_by_mask(mask)

        kept = np.asarray(filtered.keypoints_xy)
        assert kept.shape[0] == filtered.observation_count
        # The surviving rows are the source rows of the surviving points, in
        # order -- the same selection the feature indexes make.
        point_indexes = np.asarray(recon.track_point_indexes)
        expected = keypoints[mask[point_indexes]]
        np.testing.assert_array_equal(kept, expected)


class TestSaveTimestamp:
    """``save`` takes its timestamp from the writer, and it is not hashed."""

    def test_metadata_timestamp_is_the_one_written(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        first = tmp_path / "first.sfmr"
        recon.save(first, operation="xform")

        stored = read_sfmr_metadata(first)
        assert recon.metadata()["timestamp"] == stored["timestamp"]
        assert stored["timestamp"] != ""

        # A second save of the same value stamps a new time and stores the same
        # content hash: the timestamp lives outside every section digest.
        time.sleep(0.02)
        second = tmp_path / "second.sfmr"
        recon.save(second, operation="xform")
        restored = read_sfmr_metadata(second)

        assert recon.metadata()["timestamp"] == restored["timestamp"]
        assert restored["timestamp"] != stored["timestamp"]
        assert read_sfmr_content_hash(first) == read_sfmr_content_hash(second)


class TestStatedWorkspacePath:
    """``save(workspace_path=...)`` records that path instead of measuring one."""

    def test_the_stated_path_is_what_the_file_records(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        out = tmp_path / "stated.sfmr"
        recon.save(out, operation="xform", workspace_path=".")
        assert read_sfmr_metadata(out)["workspace"]["relative_path"] == "."

        # An empty statement is the format's "none recorded", not a fallback to
        # measuring; a backslash statement lands as the POSIX field it is.
        none = tmp_path / "none.sfmr"
        recon.save(none, operation="xform", workspace_path="")
        assert read_sfmr_metadata(none)["workspace"]["relative_path"] == ""
        windows = tmp_path / "windows.sfmr"
        recon.save(windows, operation="xform", workspace_path=r"..\shared\ws")
        assert (
            read_sfmr_metadata(windows)["workspace"]["relative_path"] == "../shared/ws"
        )

    def test_a_stated_path_without_an_operation_is_refused(
        self, seoul_bull_sfmr_only, tmp_path
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        out = tmp_path / "unstamped.sfmr"
        with pytest.raises(ValueError, match="stamped save"):
            recon.save(out, workspace_path=".")


class TestSubsetByImageIndices:
    """A reordered image list keeps every track sorted by point then image."""

    def test_a_reordered_subset_keeps_each_track_in_image_order(self):
        recon = SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
        n_obs = len(np.asarray(recon.track_image_indexes))
        counts = np.asarray(recon.observation_counts).astype(np.int64)
        # A confidence that names its row, so it can be followed, and each
        # point's reference on its last observation, which the reversal below
        # moves to the front of its track.
        recon = recon.clone_with_changes(
            observation_confidence=(np.arange(n_obs) % 251 + 1).astype(np.uint8),
            reference_observations=(counts - 1).astype(np.int32),
        )
        images = np.asarray(recon.track_image_indexes).astype(np.int64)
        points = np.asarray(recon.track_point_indexes).astype(np.int64)
        keypoints = np.asarray(recon.keypoints_xy)
        confidence = np.asarray(recon.observation_confidence)
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
        refs = np.asarray(recon.reference_observations).astype(np.int64)

        # Reverse the images and drop one, so every image is renumbered.
        keep = np.array(
            [i for i in reversed(range(recon.image_count)) if i != 3], dtype=np.uint32
        )
        new_of = {int(old): new for new, old in enumerate(keep)}
        out = recon.subset_by_image_indices(keep, False)

        out_images = np.asarray(out.track_image_indexes).astype(np.int64)
        out_points = np.asarray(out.track_point_indexes).astype(np.int64)
        order = np.lexsort((out_images, out_points))
        np.testing.assert_array_equal(order, np.arange(len(order)))

        # Each row carries the keypoint and confidence of the row it came from.
        expected = []
        for p in range(recon.point_count):
            rows = [
                (new_of[int(images[k])], k)
                for k in range(offsets[p], offsets[p] + counts[p])
                if int(images[k]) in new_of
            ]
            expected.extend(k for _, k in sorted(rows))
        expected = np.array(expected)
        np.testing.assert_array_equal(out_points, points[expected])
        np.testing.assert_array_equal(np.asarray(out.keypoints_xy), keypoints[expected])
        np.testing.assert_array_equal(
            np.asarray(out.observation_confidence), confidence[expected]
        )

        # Each reference still names the observation in the same image.
        out_refs = np.asarray(out.reference_observations).astype(np.int64)
        out_counts = np.asarray(out.observation_counts).astype(np.int64)
        out_offsets = np.concatenate([[0], np.cumsum(out_counts)[:-1]])
        checked = 0
        for p in np.flatnonzero(refs >= 0):
            image = int(images[offsets[p] + refs[p]])
            if image not in new_of:
                assert out_refs[p] == -1
                continue
            assert out_images[out_offsets[p] + out_refs[p]] == new_of[image]
            checked += 1
        assert checked > 0


class TestFromDataNormals:
    """``from_data`` keeps the dict's ``normals_xyz`` as ``write_sfmr`` does:
    set rows are kept, zero rows get mean-viewing normals, a missing key fills
    every row and an explicit ``None`` gives no normals."""

    @staticmethod
    def _build(data: dict) -> SfmrReconstruction:
        return SfmrReconstruction.from_data(SEOUL_BULL_GROUND_TRUTH.parent, data)

    def _mean_viewing(self, data: dict) -> np.ndarray:
        data = dict(data)
        del data["normals_xyz"]
        return np.asarray(self._build(data).normals)

    def test_a_read_dict_keeps_its_normals(self):
        from sfmtool.fileio import read_sfmr

        data = without_odd_finite_frames(read_sfmr(SEOUL_BULL_GROUND_TRUTH))
        normals = data["normals_xyz"]
        # The finite points left without a frame hold normals that are not
        # their mean-viewing ones, so a build that replaced them would be seen.
        unpatched = (data["positions_xyzw"][:, 3] != 0.0) & ~np.any(
            data["patch_u_halfvec_xyz"] != 0.0, axis=1
        )
        assert unpatched.any()
        mean_viewing = self._mean_viewing(data)
        assert not np.allclose(normals[unpatched], mean_viewing[unpatched], atol=1e-3)

        built = self._build(data)
        assert built.has_normals
        assert np.asarray(built.normals).tobytes() == normals.tobytes()

    def test_a_missing_key_and_zero_rows_get_mean_viewing_normals(self):
        from sfmtool.fileio import read_sfmr

        data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
        mean_viewing = self._mean_viewing(data)
        assert mean_viewing.shape == data["normals_xyz"].shape
        finite = data["positions_xyzw"][:, 3] != 0.0
        np.testing.assert_allclose(
            np.linalg.norm(mean_viewing[finite], axis=1), 1.0, atol=1e-5
        )
        assert not mean_viewing[~finite].any()

        zeros = dict(data, normals_xyz=np.zeros_like(data["normals_xyz"]))
        assert np.asarray(self._build(zeros).normals).tobytes() == (
            mean_viewing.tobytes()
        )

        # Only the zero rows are filled; the others are kept.
        partial = data["normals_xyz"].copy()
        partial[::2] = 0.0
        built = np.asarray(self._build(dict(data, normals_xyz=partial)).normals)
        assert built[1::2].tobytes() == data["normals_xyz"][1::2].tobytes()
        assert built[::2].tobytes() == mean_viewing[::2].tobytes()

    def test_none_gives_no_normals(self):
        from sfmtool.fileio import read_sfmr

        data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
        data["normals_xyz"] = None
        # A confidence rates the stored normals, so it goes with them.
        data["normal_confidence"] = None
        built = self._build(data)
        assert not built.has_normals
        assert not np.asarray(built.normals).any()


def test_inspect_point_refuses_an_index_past_the_points():
    recon = SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))
    n = recon.point_count
    assert len(recon.inspect_point(n - 1)["observations"]) > 0
    for index in (n, 2**63):
        with pytest.raises(
            IndexError,
            match=f"^point index {index} is past the reconstruction's {n} points$",
        ):
            recon.inspect_point(index)


def _with_a_repeat_observation() -> SfmrReconstruction:
    """The ground truth with the first observation of the first point stated a
    second time, 5 px off."""
    recon = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
    rows = np.insert(np.arange(recon.observation_count), 1, 0)
    keypoints = recon.keypoints_xy[rows]
    keypoints[1] += 5.0
    return recon.clone_with_changes(
        track_image_indexes=recon.track_image_indexes[rows],
        track_point_indexes=recon.track_point_indexes[rows],
        track_feature_indexes=np.arange(len(rows), dtype=np.uint32),
        keypoints_xy=keypoints,
        patches=None,
    )


@pytest.mark.parametrize("call", ["from_data", "drop_repeat_observations"])
def test_a_progress_receives_the_reports_and_stops_the_call(
    call, seoul_bull_workspace_once
):
    """The call counts the images it reads and the images whose depth
    statistics are done, its fraction runs once to the end, and a cancelled
    ``Progress`` and an exception from ``on_event`` are raised from it."""
    if call == "from_data":
        from sfmtool.fileio import read_sfmr

        data = read_sfmr(seoul_bull_workspace_once)
        # Without the column, the pixels are read from the `.sift` files.
        del data["keypoints_xy"]
        n = len(data["image_names"])

        def run(progress):
            return SfmrReconstruction.from_data(
                seoul_bull_workspace_once.parent, data, progress=progress
            )

        phases = ["keypoints", "Compute depth statistics"]
    else:
        repeated = _with_a_repeat_observation()
        n = repeated.image_count

        def run(progress):
            return repeated.drop_repeat_observations(progress=progress)

        phases = ["Compute depth statistics"]

    events = []
    result = run(Progress(on_event=events.append))
    if call == "from_data":
        assert result.keypoints_xy is not None
    else:
        assert result[1] == {"observations_dropped": 1, "points_changed": 1}
    assert [e.phase for e in events if isinstance(e, Event.Enter)] == phases
    counts = [(e.done, e.total, e.unit) for e in events if isinstance(e, Event.Count)]
    reads = [(k, n, "image") for k in range(1, n + 1)] if call == "from_data" else []
    assert counts == [*reads, (0, n, "images"), (n, n, "images")]
    fractions = [e.of_whole for e in events if isinstance(e, Event.Fraction)]
    # Never back, but for the rounding of the shares' ends.
    assert np.all(np.diff(fractions) >= -1e-6)
    assert fractions[-1] == pytest.approx(1.0)

    cancelled = Progress()
    cancelled.cancel()
    with pytest.raises(InterruptedError):
        run(cancelled)

    # An exception from the handler stops the call and is raised from it.
    def refuse(event):
        if isinstance(event, Event.Enter) and event.phase == phases[-1]:
            raise RuntimeError("stop here")

    with pytest.raises(RuntimeError, match="stop here"):
        run(Progress(on_event=refuse))
