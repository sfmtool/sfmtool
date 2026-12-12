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
from tests.conftest import cancel_as_called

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

# The kernels the cancel test runs, one of each kind of batch: the
# localizer, whose errors are a ``PhotographReadError``, and the observation
# read, whose errors are a ``CloudRenderError``.
CANCEL = ["localize_keypoints", "read_observations"]

# How many copies of the ground truth's 280 points the ``many`` cloud holds:
# the localizer takes about 4 s over its 16800 patches on the development
# machine, and 80 s of CPU time, a patch 4.8 ms of CPU time.
COPIES = 60

# How many copies the Ctrl+C test's cloud holds, ten times ``many``'s: a whole
# run would take about 15 minutes of CPU time, so a run stopped a moment in has
# used a small part of it, even when a loaded machine stops it late.
SIGNALLED_COPIES = 600


def _copies(scene, copies):
    """``copies`` copies of the ground truth's points as one cloud, with the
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
    track_points = np.concatenate([points + k * n for k in range(copies)])
    track_images = np.tile(image_indexes, copies)
    cloud = PatchCloud.from_tracks(
        views,
        np.tile(np.asarray(recon.positions_xyzw, np.float64), (copies, 1)),
        track_points.astype(np.uint32),
        track_images,
        normal="mean_viewing",
        extent="pixel_radius",
        extent_value=4.0,
    )
    track: dict[int, list[int]] = {}
    for point, image in zip(points.tolist(), image_indexes.tolist()):
        track.setdefault(point, []).append(image)
    patch_views = {
        point + k * n: list(track[point]) for k in range(copies) for point in track
    }
    return cloud, views, patch_views, images


@pytest.fixture(scope="module")
def many(scene):
    """``COPIES`` copies of the ground truth's points as one cloud, with the
    ``CameraViews`` of its images and each copy's track as its patch views."""
    return _copies(scene, COPIES)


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


@pytest.mark.parametrize("name", CANCEL)
def test_cancelling_the_progress_stops_the_kernel(scene, name):
    """A cancel made once the binding has accepted the ``Progress`` stops the
    kernel before it has finished a patch, and the call raises
    ``InterruptedError``. A SIGINT pending as the call is entered runs a
    handler that cancels the ``Progress``; the binding runs the handlers once
    after its own check of the cancel and before it starts the kernel on a
    thread of its own, so the kernel starts with the cancel set however fast
    it is, and its check before each patch stops it."""
    recon, cloud, images = scene
    progress = Progress()
    ended = cancel_as_called(
        name,
        progress,
        lambda: KERNELS[name](cloud, recon, images, progress=progress),
    )
    assert ended == ["c_exception"]
    assert progress.is_cancelled
    assert progress.collected().count() is None


class _Interrupted(Exception):
    """What the test's SIGINT handler raises in place of KeyboardInterrupt."""


def _cpu_seconds(call):
    """The CPU time, over all the process's threads, that ``call()`` takes."""
    started = time.process_time()
    call()
    return time.process_time() - started


@pytest.fixture(scope="module")
def cpu_seconds_per_patch(scene):
    """The CPU time the localizer takes per patch, over all the process's
    threads, on a cloud of two copies of the ground truth's points: 4.6 to
    5.4 ms on the development machine, as on clouds of 6 and 60 copies."""
    cloud, views, patch_views, images = _copies(scene, 2)
    used = _cpu_seconds(
        lambda: cloud.localize_keypoints(views, images, patch_views=patch_views)
    )
    return used / len(cloud)


@pytest.fixture(scope="module")
def signalled(scene):
    """``SIGNALLED_COPIES`` copies of the ground truth's points, as ``many``
    holds ``COPIES``."""
    return _copies(scene, SIGNALLED_COPIES)


@pytest.mark.parametrize("given", [True, False], ids=["progress", "no_progress"])
def test_a_signal_stops_the_kernel_promptly(signalled, cpu_seconds_per_patch, given):
    """A SIGINT raised from another thread 0.2 s into a localizer run over
    ``SIGNALLED_COPIES`` copies of the ground truth's points stops it partway,
    with a ``Progress`` or without one, and the binding raises what the
    handler raised. Every patch kernel runs through the same path
    (``Watch::Polled``), so one stands for them: the calling thread runs the
    handlers every 50 ms, and each worker stops before its next patch.

    The run is judged by the CPU time it used, over all the process's
    threads, against the CPU time a whole run would take, estimated from
    ``cpu_seconds_per_patch``: it used less than a tenth. A whole run takes
    about 15 minutes of CPU time on the development machine, and the stopped
    one 3 to 5 s. CPU time, unlike the time until the call returns, does not
    grow when a loaded machine runs the thread that raises the signal, or the
    calling thread's next look at the handlers, late: the workers do only as
    much work as they are given processor time for. A binding that ran the
    handlers only once the run ended, or workers that ignored the cancel
    flag, would use the whole run's CPU time and fail the test. The handler
    is the test's own, so a late signal cannot stop the test session."""
    cloud, views, patch_views, images = signalled

    def handler(signum, frame):
        raise _Interrupted

    previous = signal.signal(signal.SIGINT, handler)
    timer = threading.Timer(0.2, signal.raise_signal, args=(signal.SIGINT,))
    progress = Progress() if given else None
    try:
        started = time.process_time()
        timer.start()
        with pytest.raises(_Interrupted):
            cloud.localize_keypoints(
                views, images, patch_views=patch_views, progress=progress
            )
        used = time.process_time() - started
    finally:
        timer.cancel()
        timer.join(timeout=10)
        signal.signal(signal.SIGINT, previous)
    assert not timer.is_alive()
    whole = cpu_seconds_per_patch * len(cloud)
    assert used < whole / 10, (
        f"the stopped run used {used:.1f} s of CPU time, and a whole run "
        f"is estimated to take {whole:.0f} s"
    )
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


def test_cancelling_the_progress_stops_a_cloud_build(scene, many):
    """A cancel that lands while ``from_tracks`` runs stops it before it has
    built the cloud, and the call raises ``InterruptedError``. A SIGINT
    pending as the call is entered runs a handler that cancels the
    ``Progress``. With no ``on_event`` the build runs on the calling thread
    and runs the handlers at its first event, the ``finite patch frames``
    phase opening (mean-viewing normals need no spatial index), so the cancel
    lands inside the build however fast it is, and the build stops before it
    frames a patch."""
    recon, _, _ = scene
    views = many[1]
    positions = np.asarray(recon.positions_xyzw, np.float64)
    points = np.asarray(recon.track_point_indexes, np.uint32)
    images = np.asarray(recon.track_image_indexes, np.uint32)
    progress = Progress()
    ended = cancel_as_called(
        "from_tracks",
        progress,
        lambda: PatchCloud.from_tracks(
            views,
            positions,
            points,
            images,
            normal="mean_viewing",
            extent="pixel_radius",
            extent_value=4.0,
            progress=progress,
        ),
    )
    assert ended == ["c_exception"]
    assert progress.is_cancelled
    assert [phase.name for phase in progress.collected().phases()] == [
        "finite patch frames"
    ]


# How many times the spawn test spawns a candidate of each finite patch of
# the ``many`` cloud: a whole run would take about 17 minutes of CPU time on
# the development machine, so a run stopped a moment in has used a small
# part of it, even when a loaded machine stops it late.
SPAWN_ROUNDS = 10


def test_cancelling_the_progress_stops_spawning(scene, many):
    """Cancelling the ``Progress`` 0.2 s into a spawn of ``SPAWN_ROUNDS``
    candidates per finite patch of the ``many`` cloud stops it partway with
    ``InterruptedError``: the spawn polls the flag before each candidate it
    localizes.

    The spawn reports no count, so the run is judged by the CPU time it used,
    over all the process's threads, against the CPU time a whole run would
    take, estimated from a spawn of 200 candidates in this process: it used
    less than a tenth. A whole run takes about 17 minutes of CPU time on the
    development machine, a candidate about 6.5 ms over a long run and 6 to
    9 ms over the 200, and the stopped one 3 to 5 s. CPU time, unlike the
    time until the call returns, does not grow when a loaded machine runs the
    thread that cancels late, and a spawn that ignored the flag would use the
    whole run's CPU time and fail the test."""
    recon, _, _ = scene
    cloud, views, patch_views, images = many
    finite = np.asarray(recon.positions_xyzw)[:, 3] != 0
    point_indexes = np.asarray(cloud.point_indexes)
    parents = np.flatnonzero(finite[point_indexes % recon.point_count])

    def spawn_args(parents):
        return (
            views,
            images,
            cloud,
            parents.astype(np.uint32),
            np.zeros((len(parents), 2), np.float64),
            [patch_views[int(point_indexes[i])] for i in parents],
        )

    few = spawn_args(parents[:200])
    per_candidate = _cpu_seconds(lambda: spawn_candidate_tracks(*few)) / 200
    every = spawn_args(np.tile(parents, SPAWN_ROUNDS))
    progress = Progress()
    timer = threading.Timer(0.2, progress.cancel)
    try:
        started = time.process_time()
        timer.start()
        with pytest.raises(InterruptedError):
            spawn_candidate_tracks(*every, progress=progress)
        used = time.process_time() - started
    finally:
        timer.cancel()
        timer.join(timeout=10)
    assert progress.is_cancelled
    whole = per_candidate * len(every[3])
    assert used < whole / 10, (
        f"the stopped spawn used {used:.1f} s of CPU time, and a whole one "
        f"is estimated to take {whole:.0f} s"
    )
