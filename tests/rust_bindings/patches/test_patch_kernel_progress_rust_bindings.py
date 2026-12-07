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
``CloudRenderError``; the Ctrl+C test runs the localizer."""

import signal
import threading
import time
from pathlib import Path

import pytest

from sfmtool.fileio import read_image_rgb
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

# Settings under which the localizer takes about 3 s over the 280 points on
# the development machine, a patch about 0.1 s, so a run stopped a moment in
# has far from finished.
SLOW_LOCALIZE = {"resolution": 192, "search": 48}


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
def test_a_signal_stops_the_kernel_promptly(scene, given):
    """A SIGINT raised from another thread 0.2 s into a localizer run of
    about 3 s stops it, with a ``Progress`` or without one, and the binding
    raises what the handler raised. Every patch kernel runs through the same
    path (``Watch::Polled``), so one stands for them. The run returns well
    before it would have ended: the calling thread runs the handlers within
    50 ms, and each worker stops before its next patch, so the run returns
    once the patches under way end, about 0.1 s after the signal on the
    development machine. The handler is the test's own, so a late signal
    cannot stop the test session."""
    recon, cloud, images = scene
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
            cloud.localize_keypoints(recon, images, progress=progress, **SLOW_LOCALIZE)
        returned = time.perf_counter()
    finally:
        timer.cancel()
        timer.join(timeout=10)
        signal.signal(signal.SIGINT, previous)
    assert not timer.is_alive()
    assert returned - sent[0] < 1.5
    if progress is not None:
        assert progress.is_cancelled
        count = progress.collected().count()
        assert count is None or count.done < len(cloud)
