# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The patch kernels' ``progress``: each of ``PatchCloud``'s six batch
kernels counts its ``patches`` in order through a
``sfmtool.progress.Progress``, a cancelled ``Progress`` stops it with
``InterruptedError``, and Ctrl+C stops it promptly with or without one, since
each runs on a thread of its own while the calling thread runs the signal
handlers every 50 ms.

The cancel tests run the two kinds of batch: the localizer, whose errors are
a ``PhotographReadError``, and the observation read, whose errors are a
``CloudRenderError``; the Ctrl+C test runs the localizer.

The builds ``PatchCloud.from_reconstruction`` and ``from_tracks`` report
their phases through their ``progress`` and stop with ``InterruptedError``
when it is cancelled, and so does ``spawn_candidate_tracks``, which reports
nothing."""

import signal
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from sfmtool.fileio import read_image_rgb
from sfmtool.patches import CameraViews, PatchCloud, spawn_candidate_tracks
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import SfmrReconstruction

GROUND_TRUTH = (
    Path(__file__).parents[3]
    / "test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr"
)


@pytest.fixture(scope="module")
def scene():
    """The seoul_bull ground truth (280 points with patch frames, inline
    keypoints and bitmaps), its patch cloud and its 17 photographs."""
    recon = SfmrReconstruction.load(str(GROUND_TRUTH))
    images = [
        read_image_rgb(Path(recon.workspace_dir) / name) for name in recon.image_names
    ]
    return recon, recon.patches, images


KERNELS = {
    "select_views": lambda cloud, recon, images, **kw: cloud.select_views(
        recon, images, **kw
    ),
    "localize_keypoints": lambda cloud, recon, images, **kw: cloud.localize_keypoints(
        recon, images, **kw
    ),
    "refine_keypoints": lambda cloud, recon, images, **kw: cloud.refine_keypoints(
        recon, images, **kw
    ),
    "validate_member_coherence": lambda cloud, recon, images, **kw: (
        cloud.validate_member_coherence(recon, images, **kw)
    ),
    "render_bitmaps": lambda cloud, recon, images, **kw: cloud.render_bitmaps(
        recon, images, **kw
    ),
    "read_observations": lambda cloud, recon, images, **kw: cloud.read_observations(
        recon, images, **kw
    ),
}

# Settings under which a patch takes long enough that a run cancelled at its
# first count has counted a small part of the 280 patches (6 of the
# localizer's and 30 to 60 of the read's on the development machine), from
# the patches the workers had under way.
CANCEL = {
    "localize_keypoints": {"resolution": 96, "search": 24},
    "read_observations": {"resolution": 128},
}

# How many copies of the ground truth's 280 points the Ctrl+C test's cloud
# holds: the localizer takes about 3.4 s over the 16800 patches on the
# development machine, a patch a few milliseconds, so a run stopped a moment
# in has far from finished, and the patches under way end soon after the
# signal even on a loaded machine.
COPIES = 60


@pytest.fixture(scope="module")
def many(scene):
    """``COPIES`` copies of the ground truth's points as one cloud, with the
    ``CameraViews`` of its images and each copy's track as its patch views."""
    recon, _, images = scene
    views = CameraViews(
        recon.cameras,
        np.asarray(recon.quaternions_wxyz, np.float64),
        np.asarray(recon.translations, np.float64),
        np.asarray(recon.camera_indexes, np.uint32),
    )
    n = recon.point_count
    points = np.asarray(recon.track_point_indexes, np.uint32)
    image_indexes = np.asarray(recon.track_image_indexes, np.uint32)
    track_points = np.concatenate([points + k * n for k in range(COPIES)])
    track_images = np.tile(image_indexes, COPIES)
    cloud = PatchCloud.from_tracks(
        views,
        np.tile(np.asarray(recon.positions_xyzw, np.float64), (COPIES, 1)),
        track_points.astype(np.uint32),
        track_images,
        normal="mean_viewing",
        extent="pixel_radius",
        extent_value=4.0,
    )
    patch_views: dict[int, list[int]] = {}
    for point, image in zip(track_points.tolist(), track_images.tolist()):
        patch_views.setdefault(point, []).append(image)
    return cloud, views, patch_views, images


@pytest.mark.parametrize("name", list(KERNELS))
def test_each_kernel_counts_its_patches_in_order(scene, name):
    """Each kernel reports a ``patches`` count of the whole cloud, never
    going back, and ends at the cloud's size; ``collected()`` reads the
    last."""
    recon, cloud, images = scene
    counts = []

    def keep(event):
        if isinstance(event, Event.Count):
            counts.append(event)

    progress = Progress(on_event=keep)
    KERNELS[name](cloud, recon, images, progress=progress)
    n = len(cloud)
    assert {(c.total, c.unit) for c in counts} == {(n, "patches")}
    done = [c.done for c in counts]
    assert done == sorted(set(done)), done
    assert done[-1] == n
    count = progress.collected().count()
    assert (count.done, count.total, count.unit) == (n, n, "patches")


@pytest.mark.parametrize("name", list(CANCEL))
def test_cancelling_the_progress_stops_the_kernel(scene, name):
    """Cancelling the ``Progress`` at its first count stops the run before it
    has counted every patch, and the call raises ``InterruptedError``."""
    recon, cloud, images = scene
    progress = Progress(
        on_event=lambda e: progress.cancel() if isinstance(e, Event.Count) else None
    )
    with pytest.raises(InterruptedError):
        KERNELS[name](cloud, recon, images, progress=progress, **CANCEL[name])
    assert progress.is_cancelled
    assert progress.collected().count().done < len(cloud)


class _Interrupted(Exception):
    """What the test's SIGINT handler raises in place of KeyboardInterrupt."""


@pytest.mark.parametrize("given", [True, False], ids=["progress", "no_progress"])
def test_a_signal_stops_the_kernel_promptly(many, given):
    """A SIGINT raised from another thread 0.2 s into a localizer run of
    several seconds stops it, with a ``Progress`` or without one, and the binding
    raises what the handler raised. Every patch kernel runs through the same
    path (``Watch::Polled``), so one stands for them. The run returns well
    before it would have ended: the calling thread runs the handlers within
    50 ms, and each worker stops before its next patch, so the run returns
    once the patches under way end, 0.05 to 0.12 s after the signal on the
    development machine. The handler is the test's own, so a late signal
    cannot stop the test session."""
    cloud, views, patch_views, images = many
    sent = []

    def fire():
        sent.append(time.perf_counter())
        signal.raise_signal(signal.SIGINT)

    def handler(signum, frame):
        raise _Interrupted

    previous = signal.signal(signal.SIGINT, handler)
    timer = threading.Timer(0.2, fire)
    progress = Progress() if given else None
    try:
        timer.start()
        with pytest.raises(_Interrupted):
            cloud.localize_keypoints(
                views, images, patch_views=patch_views, progress=progress
            )
        returned = time.perf_counter()
    finally:
        timer.cancel()
        timer.join(timeout=10)
        signal.signal(signal.SIGINT, previous)
    assert not timer.is_alive()
    assert returned - sent[0] < 1.0
    if progress is not None:
        assert progress.is_cancelled
        count = progress.collected().count()
        assert count is None or count.done < len(cloud)


BUILDS = {
    "from_reconstruction": lambda recon, views, **kw: PatchCloud.from_reconstruction(
        recon, **kw
    ),
    "from_tracks": lambda recon, views, **kw: PatchCloud.from_tracks(
        views,
        np.asarray(recon.positions_xyzw, np.float64),
        np.asarray(recon.track_point_indexes, np.uint32),
        np.asarray(recon.track_image_indexes, np.uint32),
        **kw,
    ),
}


@pytest.mark.parametrize("name", list(BUILDS))
def test_each_cloud_build_reports_its_phases(scene, many, name):
    """A build with geometric normals and pixel-radius extents closes the
    phases ``patch spatial index`` and ``finite patch frames``, in that
    order, in the ``Progress`` it is given."""
    recon, _, _ = scene
    views = many[1]
    progress = Progress()
    cloud = BUILDS[name](
        recon,
        views,
        normal="geometric",
        extent="pixel_radius",
        extent_value=4.0,
        progress=progress,
    )
    assert len(cloud) > 0
    names = [phase.name for phase in progress.collected().phases()]
    assert "patch spatial index" in names, names
    assert "finite patch frames" in names, names
    assert names.index("patch spatial index") < names.index("finite patch frames")


# How many copies of the ground truth's 280 points the cancelled build holds:
# framing them with mean-viewing normals takes about 0.35 s on the
# development machine, polling the cancel flag at 200 boundaries, so the
# cancel its first event's handler asks for, delivered within 50 ms, lands
# well before it ends.
BUILD_COPIES = 3000


def test_cancelling_the_progress_stops_a_cloud_build(scene, many):
    """Cancelling the ``Progress`` at its first event stops ``from_tracks``
    before it has built the cloud, and the call raises
    ``InterruptedError``."""
    recon, _, _ = scene
    views = many[1]
    n = recon.point_count
    points = np.asarray(recon.track_point_indexes, np.uint32)
    progress = Progress(on_event=lambda e: progress.cancel())
    with pytest.raises(InterruptedError):
        PatchCloud.from_tracks(
            views,
            np.tile(np.asarray(recon.positions_xyzw, np.float64), (BUILD_COPIES, 1)),
            np.concatenate([points + k * n for k in range(BUILD_COPIES)]).astype(
                np.uint32
            ),
            np.tile(np.asarray(recon.track_image_indexes, np.uint32), BUILD_COPIES),
            normal="mean_viewing",
            extent="pixel_radius",
            extent_value=4.0,
            progress=progress,
        )
    assert progress.is_cancelled


def test_cancelling_the_progress_stops_spawning(scene, many):
    """Cancelling the ``Progress`` 0.2 s into a spawn of one candidate per
    finite patch of the ``many`` cloud, several seconds of work, stops it
    with ``InterruptedError`` well before it would have ended: the spawn
    polls the flag before each candidate it localizes."""
    recon, _, _ = scene
    cloud, views, patch_views, images = many
    finite = np.asarray(recon.positions_xyzw)[:, 3] != 0
    point_indexes = np.asarray(cloud.point_indexes)
    parents = np.flatnonzero(finite[point_indexes % recon.point_count])
    n = len(parents)
    progress = Progress()
    timer = threading.Timer(0.2, progress.cancel)
    try:
        started = time.perf_counter()
        timer.start()
        with pytest.raises(InterruptedError):
            spawn_candidate_tracks(
                views,
                images,
                cloud,
                parents.astype(np.uint32),
                np.zeros((n, 2), np.float64),
                [patch_views[int(point_indexes[i])] for i in parents],
                progress=progress,
            )
        returned = time.perf_counter()
    finally:
        timer.cancel()
        timer.join(timeout=10)
    assert progress.is_cancelled
    assert returned - started < 1.2
