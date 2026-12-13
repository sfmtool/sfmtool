# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the refine_cluster_patches Rust binding: tiny synthetic images
end-to-end, dict schema/dtypes, and input validation."""

import numpy as np
import pytest

from sfmtool.matching import refine_cluster_patches
from tests.conftest import cancel_as_called

# sfmtool_matches_format::ClusterMemberStatus discriminants.
STATUS_REFERENCE = 0
STATUS_KEPT = 1
STATUS_REJECTED_LOW_ZNCC = 2
STATUS_NOT_EVALUATED = 5
STATUS_REJECTED_UNLOCALIZABLE = 6
STATUS_REJECTED_UNLOCALIZABLE_REFINED = 7
STATUS_REJECTED_UNLOCALIZABLE_CELLS = 8

# sfmtool_matches_format::ClusterCellStatus discriminants.
CELL_FITTED = 0
CELL_NOT_ATTEMPTED = 3
# sfmtool_core's LoopStop discriminants, as `member_cell_loop_stop` returns them.
LOOP_NOT_RUN = 0
LOOP_MEASURED = 5


def _texture(w: int, h: int) -> np.ndarray:
    """Deterministic texture (no clipping).

    The three fine terms (periods near 5 to 7 px) make a member's own patch
    pin a position under the member gate; the smooth terms alone match
    themselves 3 template-grid px away and every member would be refused at
    the default. With only the first two fine terms, the second member's patch
    matches itself at the template-grid shift (-2, 3) on the edge of the
    square the gate searches, and reads 3; the third, in a third direction,
    removes that near-repeat.
    """
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    x += 0.5
    y += 0.5
    v = (
        127.0
        + 45.0 * np.sin(0.11 * x + 0.06 * y + 1.3)
        + 30.0 * np.sin(0.05 * x - 0.12 * y + 0.7)
        + 20.0 * np.sin(0.17 * x + 0.13 * y + 2.9)
        + 15.0 * np.sin(0.83 * x + 0.47 * y + 0.2)
        + 12.0 * np.sin(-0.52 * x + 0.88 * y + 1.1)
        + 10.0 * np.sin(0.61 * x - 0.71 * y + 2.3)
    )
    return np.clip(np.round(v), 0, 255).astype(np.uint8)


def _inputs(shift=(2.0, 1.0)):
    """Two 96x96 images (the second a rolled copy), one 2-member cluster."""
    img0 = _texture(96, 96)
    # np.roll moves content by +shift, so the point at p in img0 appears at
    # p + shift in img1 (interior support; the wrap seam is far away).
    img1 = np.roll(img0, (int(shift[1]), int(shift[0])), axis=(0, 1))
    positions = [
        np.array([[48.0, 48.0]], dtype=np.float32),
        np.array([[48.0, 48.0]], dtype=np.float32),
    ]
    affine = np.array([[[3.0, 0.0], [0.0, 3.0]]], dtype=np.float32)
    affine_shapes = [affine.copy(), affine.copy()]
    cluster_starts = np.array([0, 2], dtype=np.uint32)
    member_images = np.array([0, 1], dtype=np.uint32)
    member_features = np.array([0, 0], dtype=np.uint32)
    return (
        [img0, img1],
        positions,
        affine_shapes,
        cluster_starts,
        member_images,
        member_features,
    )


class TestRefineClusterPatches:
    def test_schema_and_recovery(self):
        images, pos, aff, starts, m_img, m_feat = _inputs()
        result = refine_cluster_patches(images, pos, aff, starts, m_img, m_feat)

        assert set(result.keys()) == {
            "reference_members",
            "member_status",
            "member_positions",
            "member_affine_shapes",
            "member_zncc",
            "member_zncc_middle",
            "member_zncc_grid",
            "member_shift_px",
            "member_consistency_residual",
            "member_refined_zncc_self_similarity_radius",
            "member_refined_zncc_self_similarity_radius_grid",
            "regate_at_refined_shape",
            "max_capped_cells",
            "rotation_starts",
            "elongated_members",
            "elongated_evaluations",
            "max_patch_elongation",
            "member_cell_shift_px",
            "member_cell_zncc",
            "member_cell_status",
            "member_cell_iterations",
            "member_cell_loop_stop",
            "member_cell_update_accepted",
            "piecewise_options",
        }
        # Without piecewise=True the per-cell columns are absent.
        for key in (
            "member_cell_shift_px",
            "member_cell_zncc",
            "member_cell_status",
            "member_cell_iterations",
            "member_cell_loop_stop",
            "member_cell_update_accepted",
            "piecewise_options",
        ):
            assert result[key] is None, key
        assert result["reference_members"].dtype == np.uint32
        assert result["reference_members"].shape == (1,)
        assert result["member_status"].dtype == np.uint8
        assert result["member_status"].shape == (2,)
        assert result["member_positions"].dtype == np.float64
        assert result["member_positions"].shape == (2, 2)
        assert result["member_affine_shapes"].dtype == np.float64
        assert result["member_affine_shapes"].shape == (2, 2, 2)
        assert result["member_zncc"].dtype == np.float32
        assert result["member_zncc_grid"].dtype == np.float32
        assert result["member_zncc_grid"].shape == (2, 3, 3)
        assert result["member_shift_px"].dtype == np.float32
        assert result["member_consistency_residual"].dtype == np.float32
        assert result["member_consistency_residual"].shape == (2,)
        # The gates at the refined shape run at their defaults and read the
        # kept member's own grid there; the reference is not read.
        assert result["regate_at_refined_shape"] is True
        assert result["max_capped_cells"] == 8
        assert result["rotation_starts"] == 12
        radius = result["member_refined_zncc_self_similarity_radius"]
        grid = result["member_refined_zncc_self_similarity_radius_grid"]
        assert radius.dtype == np.float32 and radius.shape == (2,)
        assert grid.dtype == np.float32 and grid.shape == (2, 3, 3)
        assert np.isnan(radius[0]) and np.isnan(grid[0]).all()
        assert 0.0 <= radius[1] <= 2.5
        assert np.isfinite(grid[1]).all()
        # A single pure-translation cluster fits the factorization exactly.
        assert np.isfinite(result["member_consistency_residual"]).all()
        assert (result["member_consistency_residual"] < 0.05).all()

        # Equal scales tie-break to the lowest global member index.
        assert result["reference_members"][0] == 0
        assert result["member_status"][0] == STATUS_REFERENCE
        assert result["member_zncc"][0] == pytest.approx(1.0)
        # The reference is refined against itself: its own detector affine
        # shape (3*I here) and its own keypoint position.
        s_ref = np.array([[3.0, 0.0], [0.0, 3.0]])
        np.testing.assert_allclose(result["member_affine_shapes"][0], s_ref)
        np.testing.assert_allclose(result["member_positions"][0], [48, 48])

        # The member is a pure translation of the reference: kept, so its
        # ABSOLUTE shape is S = W @ S_ref with W ~ I, and its position is the
        # refined absolute one (the reference's, moved by the true shift).
        assert result["member_status"][1] == STATUS_KEPT
        assert result["member_zncc"][1] > 0.95
        shape = result["member_affine_shapes"][1]
        np.testing.assert_allclose(shape, s_ref, atol=0.06)
        ref = np.array([48.0, 48.0])
        np.testing.assert_allclose(
            result["member_positions"][1], ref + np.array([2.0, 1.0]), atol=0.15
        )

        # ... and the relative warp recovers as S @ S_ref^-1.
        w = shape @ np.linalg.inv(result["member_affine_shapes"][0])
        np.testing.assert_allclose(w, np.eye(2), atol=0.02)

    def test_piecewise_returns_the_cells(self):
        images, pos, aff, starts, m_img, m_feat = _inputs()
        plain = refine_cluster_patches(images, pos, aff, starts, m_img, m_feat)
        result = refine_cluster_patches(
            images, pos, aff, starts, m_img, m_feat, piecewise=True, move_shape=False
        )
        shift = result["member_cell_shift_px"]
        zncc = result["member_cell_zncc"]
        status = result["member_cell_status"]
        iterations = result["member_cell_iterations"]
        assert shift.dtype == np.float32 and shift.shape == (2, 3, 3, 2)
        assert zncc.dtype == np.float32 and zncc.shape == (2, 3, 3)
        assert status.dtype == np.uint8 and status.shape == (2, 3, 3)
        assert iterations.dtype == np.uint8 and iterations.shape == (2,)
        assert set(np.unique(status).tolist()) <= set(range(6))
        stop = result["member_cell_loop_stop"]
        accepted = result["member_cell_update_accepted"]
        assert stop.dtype == np.uint8 and stop.shape == (2,)
        assert accepted.dtype == np.bool_ and accepted.shape == (2,)
        # The settings the run used: the Rust defaults, with the loop off.
        assert result["piecewise_options"] == {
            "move_shape": False,
            "cell_shift_bound_px": 2.0,
            "min_cell_zncc": 0.8,
            "min_cell_curvature": 0.02,
            "update_tolerance_px": 0.05,
            "max_iterations": 5,
        }

        # The reference is not kept: no readings, and its loop did not run.
        assert result["member_status"][0] == STATUS_REFERENCE
        assert (status[0] == CELL_NOT_ATTEMPTED).all()
        assert np.isnan(shift[0]).all() and np.isnan(zncc[0]).all()
        assert iterations[0] == 0
        assert stop[0] == LOOP_NOT_RUN and not accepted[0]

        # The kept member is a pure translation: without the loop the stage
        # measures it once, its fitted cells sit where its affine shape places
        # them, and every member output is the cascade's, bit for bit.
        assert result["member_status"][1] == STATUS_KEPT
        assert iterations[1] == 1
        assert stop[1] == LOOP_MEASURED and not accepted[1]
        fitted = status[1] == CELL_FITTED
        assert fitted.sum() >= 5
        np.testing.assert_allclose(shift[1][fitted], 0.0, atol=0.2)
        assert (zncc[1][fitted] > 0.8).all()
        for key in (
            "member_status",
            "member_positions",
            "member_affine_shapes",
            "member_zncc",
            "member_zncc_middle",
            "member_zncc_grid",
            "member_shift_px",
        ):
            np.testing.assert_array_equal(result[key], plain[key], err_msg=key)

    def test_piecewise_runs_the_loop_by_default(self):
        images, pos, aff, starts, m_img, m_feat = _inputs()
        plain = refine_cluster_patches(images, pos, aff, starts, m_img, m_feat)
        result = refine_cluster_patches(
            images, pos, aff, starts, m_img, m_feat, piecewise=True
        )
        assert result["piecewise_options"]["move_shape"] is True
        assert result["member_status"][1] == STATUS_KEPT
        assert result["member_cell_iterations"][1] >= 1
        assert result["member_cell_loop_stop"][1] not in (LOOP_NOT_RUN, LOOP_MEASURED)
        # The kept member stays with the shape the cascade found, to within
        # the fit.
        np.testing.assert_allclose(
            result["member_affine_shapes"][1],
            plain["member_affine_shapes"][1],
            atol=0.05,
        )

    def test_piecewise_settings_are_passed_through(self):
        images, pos, aff, starts, m_img, m_feat = _inputs()
        result = refine_cluster_patches(
            images,
            pos,
            aff,
            starts,
            m_img,
            m_feat,
            piecewise=True,
            move_shape=False,
            cell_shift_bound_px=3.0,
            min_cell_zncc=0.9,
            min_cell_curvature=0.05,
            update_tolerance_px=0.1,
            max_iterations=1,
        )
        assert result["piecewise_options"] == {
            "move_shape": False,
            "cell_shift_bound_px": 3.0,
            "min_cell_zncc": 0.9,
            "min_cell_curvature": 0.05,
            "update_tolerance_px": 0.1,
            "max_iterations": 1,
        }
        # Without the loop every member is rendered once.
        assert result["member_cell_iterations"].max() <= 1

    def test_out_of_range_feature_is_not_evaluated(self):
        images, pos, aff, starts, m_img, m_feat = _inputs()
        m_feat = np.array([0, 7], dtype=np.uint32)  # image 1 has 1 feature
        result = refine_cluster_patches(images, pos, aff, starts, m_img, m_feat)
        # Fewer than 2 usable members -> the whole cluster is unrefinable.
        assert result["reference_members"][0] == 0xFFFFFFFF
        assert result["member_status"].tolist() == [
            STATUS_NOT_EVALUATED,
            STATUS_NOT_EVALUATED,
        ]
        assert np.isnan(result["member_zncc"]).all()

    def test_elongated_member_is_not_evaluated_and_counted(self):
        images, pos, aff, starts, m_img, m_feat = _inputs()
        # Image 1's feature stretched 17 times along y: past the limit of 16.
        aff[1] = np.array([[[3.0, 0.0], [0.0, 51.0]]], dtype=np.float32)
        result = refine_cluster_patches(images, pos, aff, starts, m_img, m_feat)
        assert result["max_patch_elongation"] == 16.0
        assert result["elongated_members"] == 1
        assert result["elongated_evaluations"] == 0
        # One usable member is left, so the cluster is unrefinable.
        assert result["reference_members"][0] == 0xFFFFFFFF
        assert result["member_status"].tolist() == [
            STATUS_NOT_EVALUATED,
            STATUS_NOT_EVALUATED,
        ]
        plain = refine_cluster_patches(*_inputs())
        assert plain["elongated_members"] == 0
        assert plain["elongated_evaluations"] == 0

    def test_unlocalizable_member_excluded(self):
        # The member's image is flat: its own patch matches itself at every
        # shift, so it reads the largest ZNCC self-similarity radius, the
        # member gate excludes it before refinement and the 2-member cluster
        # becomes unrefinable.
        images, pos, aff, starts, m_img, m_feat = _inputs()
        images[1] = np.full_like(images[1], 127)
        result = refine_cluster_patches(images, pos, aff, starts, m_img, m_feat)
        assert result["member_status"][1] == STATUS_REJECTED_UNLOCALIZABLE
        assert np.isnan(result["member_zncc"][1])
        assert result["reference_members"][0] == 0xFFFFFFFF

        # Disabling the gate re-admits the member; the flat patch then fails
        # the downstream ZNCC vet instead.
        result = refine_cluster_patches(
            images,
            pos,
            aff,
            starts,
            m_img,
            m_feat,
            max_member_zncc_self_similarity_radius=0.0,
        )
        assert result["member_status"][1] == STATUS_REJECTED_LOW_ZNCC

    def test_rotation_starts_recover_a_turned_member(self):
        # The member's photograph is the reference's turned half a turn
        # about the keypoint at the image centre, and its SIFT seed is not
        # turned. One of the twelve default starts is the half turn; the SIFT
        # seed alone is 180 degrees off and does not recover it.
        images, pos, aff, starts, m_img, m_feat = _inputs(shift=(0.0, 0.0))
        images[1] = np.ascontiguousarray(np.rot90(images[0], 2))
        result = refine_cluster_patches(images, pos, aff, starts, m_img, m_feat)
        assert result["rotation_starts"] == 12
        assert result["member_status"][1] == STATUS_KEPT
        assert result["member_zncc"][1] > 0.95
        shape = result["member_affine_shapes"][1] / 3.0
        angle = np.degrees(
            np.arctan2(shape[1, 0] - shape[0, 1], shape[0, 0] + shape[1, 1])
        )
        assert abs(abs(angle) - 180.0) < 1.0, angle

        one = refine_cluster_patches(
            images, pos, aff, starts, m_img, m_feat, rotation_starts=1
        )
        assert one["rotation_starts"] == 1
        assert one["member_status"][1] != STATUS_KEPT

    def test_capped_cell_gate_refuses_a_member(self):
        # Texture in the left third of the patch and a flat surface over the
        # rest: the whole patch pins a position, six of its nine cells read
        # the largest radius.
        images, pos, aff, starts, m_img, m_feat = _inputs(shift=(0.0, 0.0))
        for img in images:
            img[:, 48 - 7 :] = 127
        result = refine_cluster_patches(
            images, pos, aff, starts, m_img, m_feat, max_capped_cells=5
        )
        assert result["max_capped_cells"] == 5
        assert result["member_status"][1] == STATUS_REJECTED_UNLOCALIZABLE_CELLS
        grid = result["member_refined_zncc_self_similarity_radius_grid"][1]
        assert (grid >= 3.0).sum() == 6
        # A refused member keeps its measurement.
        assert result["member_zncc"][1] > 0.99
        kept = refine_cluster_patches(images, pos, aff, starts, m_img, m_feat)
        assert kept["member_status"][1] == STATUS_KEPT

    def test_whole_grid_gate_refuses_a_member_at_its_refined_shape(self):
        # The reference shows a texture magnified 1.4 times; the member shows
        # it out of focus at its true scale, detected 1.35 times too large.
        # The seed's grid reads sharp enough to pass the up-front gate, the
        # grid at the shape the cascade recovers does not.
        def surface(zoom, fine):
            y, x = np.mgrid[0:128, 0:128].astype(np.float64) + 0.5
            x = 64.0 + (x - 64.0) / zoom
            y = 64.0 + (y - 64.0) / zoom
            v = (
                127.0
                + 40.0 * np.sin(0.11 * x + 0.06 * y + 1.3)
                + 28.0 * np.sin(0.05 * x - 0.12 * y + 0.7)
                + 20.0 * np.sin(0.17 * x + 0.13 * y + 2.9)
                + 10.0 * np.cos(0.29 * x - 0.23 * y + 0.4)
                + fine * 15.0 * np.sin(0.83 * x + 0.47 * y + 0.2)
                + fine * 12.0 * np.sin(-0.52 * x + 0.88 * y + 1.1)
            )
            return np.clip(np.round(v), 0, 255).astype(np.uint8)

        images = [surface(1.4, 1.0), surface(1.0, 0.3)]
        pos = [np.array([[64.0, 64.0]], dtype=np.float32)] * 2
        aff = [
            np.array([[[3.5, 0.0], [0.0, 3.5]]], dtype=np.float32),
            np.array([[[3.375, 0.0], [0.0, 3.375]]], dtype=np.float32),
        ]
        starts = np.array([0, 2], dtype=np.uint32)
        m_img = np.array([0, 1], dtype=np.uint32)
        m_feat = np.array([0, 0], dtype=np.uint32)
        result = refine_cluster_patches(images, pos, aff, starts, m_img, m_feat)
        assert result["member_status"][1] == STATUS_REJECTED_UNLOCALIZABLE_REFINED
        assert result["member_refined_zncc_self_similarity_radius"][1] > 2.5
        assert result["member_zncc"][1] >= 0.85
        off = refine_cluster_patches(
            images,
            pos,
            aff,
            starts,
            m_img,
            m_feat,
            regate_at_refined_shape=False,
        )
        assert off["regate_at_refined_shape"] is False
        assert off["member_status"][1] == STATUS_KEPT
        # The whole grid's gate shares the member gate's bar, so a bar of 0
        # records it off.
        no_bar = refine_cluster_patches(
            images,
            pos,
            aff,
            starts,
            m_img,
            m_feat,
            max_member_zncc_self_similarity_radius=0.0,
        )
        assert no_bar["regate_at_refined_shape"] is False
        assert no_bar["member_status"][1] == STATUS_KEPT

    def test_progress_counts_the_clusters(self):
        from sfmtool.progress import Event, Progress

        images, pos, aff, starts, m_img, m_feat = _inputs()
        counts = []
        progress = Progress(
            on_event=lambda e: counts.append(e) if isinstance(e, Event.Count) else None
        )
        refine_cluster_patches(
            images, pos, aff, starts, m_img, m_feat, progress=progress
        )
        # One cluster: one count, at the end.
        assert [(c.done, c.total, c.unit) for c in counts] == [(1, 1, "clusters")]
        count = progress.collected().count()
        assert (count.done, count.total, count.unit) == (1, 1, "clusters")


def _many_clusters(n: int):
    """:func:`_inputs`' cluster repeated ``n`` times: ``n`` clusters, each
    the same two members, so a run takes about ``n`` times one cluster's
    work (60000 take 3 to 10 s on the development machine)."""
    images, pos, aff, _, m_img, m_feat = _inputs()
    starts = (np.arange(n + 1) * 2).astype(np.uint32)
    return (
        images,
        pos,
        aff,
        starts,
        np.tile(m_img, n).astype(np.uint32),
        np.tile(m_feat, n).astype(np.uint32),
    )


@pytest.fixture(scope="module")
def cpu_seconds_per_cluster():
    """The CPU time, over all the process's threads, that a run of 2000 of
    :func:`_many_clusters`' clusters takes per cluster, in this process. A run
    this small has more overhead per cluster than a long one (1.5 to 2.1 ms
    against 0.8 to 1 ms on the development machine), so it overstates what a
    long run takes, by up to about three times."""
    import time

    n = 2000
    inputs = _many_clusters(n)
    started = time.process_time()
    refine_cluster_patches(*inputs)
    return (time.process_time() - started) / n


class TestStopping:
    # The size of the run the cancel test stops.
    N = 200
    # The size of the run the signal test stops, which would take about 10
    # minutes of CPU time to finish.
    SIGNALLED_N = 600000

    def test_cancelling_the_progress_stops_the_refinement(self):
        """A cancel made once the binding has accepted the ``Progress`` stops
        the refinement before it has refined a cluster, and the call raises
        ``InterruptedError``. A SIGINT pending as the call is entered runs a
        handler that cancels the ``Progress``; the binding runs the handlers
        once after its own check of the cancel and before it starts the
        refinement on a thread of its own, so the refinement starts with the
        cancel set however fast it is, and its check before each cluster
        stops it."""
        from sfmtool.progress import Progress

        inputs = _many_clusters(self.N)
        progress = Progress()
        ended = cancel_as_called(
            "refine_cluster_patches",
            progress,
            lambda: refine_cluster_patches(*inputs, progress=progress),
        )
        assert ended == ["c_exception"]
        assert progress.is_cancelled
        assert progress.collected().count() is None

    @pytest.mark.parametrize("given", [True, False], ids=["progress", "no_progress"])
    def test_a_signal_stops_the_refinement_promptly(
        self, given, cpu_seconds_per_cluster
    ):
        """A SIGINT raised from another thread 0.2 s into a run of
        ``SIGNALLED_N`` clusters stops it partway, with a ``Progress`` or
        without one, and the binding raises what the handler raised: the
        calling thread runs the handlers every 50 ms and each worker stops
        before its next cluster.

        The run is judged by the CPU time it used, over all the process's
        threads, against the CPU time a whole run would take, estimated from
        ``cpu_seconds_per_cluster``: it used less than a tenth. A whole run
        takes about 10 minutes of CPU time on the development machine, and
        the stopped one 3.5 to 7 s, mostly the 0.2 s before the signal on
        each of its 32 threads. CPU time, unlike the time until the call
        returns, does not grow when a loaded machine runs the thread that
        raises the signal, or the calling thread's next look at the handlers,
        late: the workers do only as much work as they are given processor
        time for. A binding that ran the handlers only once the run ended, or
        workers that ignored the cancel flag, would use the whole run's CPU
        time and fail the test. The handler is the test's own, so a late
        signal cannot stop the test session."""
        import signal
        import threading
        import time

        from sfmtool.progress import Progress

        class Interrupted(Exception):
            pass

        def handler(signum, frame):
            raise Interrupted

        inputs = _many_clusters(self.SIGNALLED_N)
        progress = Progress() if given else None
        previous = signal.signal(signal.SIGINT, handler)
        timer = threading.Timer(0.2, signal.raise_signal, args=(signal.SIGINT,))
        try:
            started = time.process_time()
            timer.start()
            with pytest.raises(Interrupted):
                refine_cluster_patches(*inputs, progress=progress)
            used = time.process_time() - started
        finally:
            timer.cancel()
            timer.join(timeout=10)
            signal.signal(signal.SIGINT, previous)
        assert not timer.is_alive()
        whole = cpu_seconds_per_cluster * self.SIGNALLED_N
        assert used < whole / 10, (
            f"the stopped run used {used:.1f} s of CPU time, and a whole run "
            f"is estimated to take {whole:.0f} s"
        )
        if progress is not None:
            assert progress.is_cancelled
            count = progress.collected().count()
            assert count is None or count.done < self.SIGNALLED_N


class TestValidation:
    def test_mismatched_list_lengths(self):
        images, pos, aff, starts, m_img, m_feat = _inputs()
        with pytest.raises(ValueError, match="must be parallel"):
            refine_cluster_patches(images, pos[:1], aff, starts, m_img, m_feat)

    def test_bad_csr(self):
        images, pos, aff, starts, m_img, m_feat = _inputs()
        bad = np.array([1, 2], dtype=np.uint32)
        with pytest.raises(ValueError, match="cluster_starts"):
            refine_cluster_patches(images, pos, aff, bad, m_img, m_feat)

    def test_member_image_out_of_range(self):
        images, pos, aff, starts, m_img, m_feat = _inputs()
        bad = np.array([0, 5], dtype=np.uint32)
        with pytest.raises(ValueError, match="out of range"):
            refine_cluster_patches(images, pos, aff, starts, bad, m_feat)

    def test_bad_shapes(self):
        images, pos, aff, starts, m_img, m_feat = _inputs()
        pos = [p.copy() for p in pos]
        pos[1] = np.zeros((1, 3), dtype=np.float32)
        with pytest.raises(ValueError):
            refine_cluster_patches(images, pos, aff, starts, m_img, m_feat)
