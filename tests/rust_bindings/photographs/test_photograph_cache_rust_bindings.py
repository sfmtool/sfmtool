# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`sfmtool.photographs.PhotographCache`: its budgets, `build_mipmaps`, `stats`,
`layout` and its reads, in a temporary workspace with a 1600 x 100 photograph,
over the 1536 px threshold, and a 60 x 40 one."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sfmtool.fileio import read_image_rgb
from sfmtool.photographs import PhotographCache
from sfmtool.progress import Event, Progress

_MIPMAP_OPTIONS = {
    "jpeg_quality": 95,
    "full_resolution_jpeg_quality": 95,
}


def _photograph(path: Path, width: int, height: int) -> Path:
    rng = np.random.default_rng(width * height)
    cv2.imwrite(str(path), rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
    return path


def test_build_mipmaps_makes_the_out_of_core_mipmaps_and_reports_each_path(tmp_path):
    (tmp_path / ".sfm-workspace.json").write_text(
        json.dumps({"version": 2, "mipmap_options": _MIPMAP_OPTIONS})
    )
    big = _photograph(tmp_path / "big.png", 1600, 100)
    small = _photograph(tmp_path / "small.png", 60, 40)
    gone = tmp_path / "gone.png"
    cache = PhotographCache(budget_bytes=0)
    progress = Progress()

    report = cache.build_mipmaps([big, small, gone], progress=progress)

    assert report["made"] == [big]
    assert report["current"] == []
    assert report["in_core"] == [small]
    [(path, message)] = report["failed"]
    assert path == gone and str(gone) in message
    assert progress.collected().values()["mipmaps_made"] == 1
    mip1 = tmp_path / ".sfm-mipmaps" / "big.png-mip1-q95-gsRGB.jpg"
    assert mip1.is_file()
    stats = cache.stats()
    assert sorted(stats) == [
        "budget_bytes",
        "build_budget_bytes",
        "build_reserved_bytes",
        "bytes",
        "decodes",
        "entries",
        "hits",
        "mipmaps_made",
        "misses",
        "photographs_decoded",
    ]
    assert (stats["budget_bytes"], stats["mipmaps_made"], stats["decodes"]) == (0, 1, 0)
    assert stats["build_reserved_bytes"] == 0

    again = cache.build_mipmaps([str(big)])
    assert (again["made"], again["current"]) == ([], [big])
    assert cache.stats()["mipmaps_made"] == 1


def test_build_mipmaps_outside_every_workspace_makes_nothing(tmp_path):
    big = _photograph(tmp_path / "big.png", 1600, 100)
    report = PhotographCache().build_mipmaps([big])
    assert report == {"made": [], "current": [], "in_core": [big], "failed": []}
    assert not (tmp_path / ".sfm-mipmaps").exists()


def test_budgets_are_the_given_ones_and_a_negative_one_is_refused():
    stats = PhotographCache(budget_bytes=5, build_budget_bytes=7).stats()
    assert (stats["budget_bytes"], stats["build_budget_bytes"]) == (5, 7)
    with pytest.raises(ValueError, match="budget_bytes"):
        PhotographCache(budget_bytes=-1)
    with pytest.raises(ValueError, match="build_budget_bytes"):
        PhotographCache(build_budget_bytes=-1)
    with pytest.raises(TypeError):
        PhotographCache(budget_bytes="1")


def _mipmap_workspace(path: Path) -> Path:
    (path / ".sfm-workspace.json").write_text(
        json.dumps({"version": 2, "mipmap_options": _MIPMAP_OPTIONS})
    )
    return path


def test_layout_describes_an_in_core_and_an_out_of_core_photograph(tmp_path):
    ws = _mipmap_workspace(tmp_path)
    big = _photograph(ws / "big.png", 1600, 100)
    small = _photograph(ws / "small.png", 60, 40)
    cache = PhotographCache(budget_bytes=0)

    events = []
    out = cache.layout(big, progress=Progress(on_event=events.append))
    # With no mipmap, the original is read for its region test.
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered == ["read original"]
    assert (out.width, out.height, out.levels) == (1600, 100, 7)
    assert out.out_of_core and out.region_readable is False
    # Level 2, 400 px wide, is the first to fit in one 512 px tile.
    assert out.stored_levels == 2
    assert out.level_sizes[:3] == [(1600, 100), (800, 50), (400, 25)]
    assert out.tile_size == 512
    assert not (ws / ".sfm-mipmaps").exists(), "a layout makes no mipmap"

    inside = cache.layout(str(small))
    assert (inside.width, inside.height) == (60, 40)
    assert not inside.out_of_core and inside.region_readable is None
    assert inside.stored_levels == 0
    assert len(inside.level_sizes) == inside.levels
    assert "PhotographLayout(width=60, height=40" in repr(inside)

    cancelled = Progress()
    cancelled.cancel()
    with pytest.raises(InterruptedError):
        cache.layout(big, progress=cancelled)


def test_reads_are_read_only_arrays_of_the_pixels_kernels_sample(tmp_path):
    ws = _mipmap_workspace(tmp_path)
    big = _photograph(ws / "big.png", 1600, 100)
    small = _photograph(ws / "small.png", 60, 40)
    cache = PhotographCache()
    events = []
    progress = Progress(on_event=events.append)

    level1 = cache.read_level(big, 1, progress=progress)
    assert progress.collected().values()["mipmaps_made"] == 1, "the read made it"
    # The build's stages, each counting levels, reported in order.
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered == ["decode", "reduce", "encode"]
    assert any(isinstance(e, Event.Count) and e.unit == "levels" for e in events)
    assert (ws / ".sfm-mipmaps" / "big.png-mip1-q95-gsRGB.jpg").is_file()
    assert level1.shape == (50, 800, 3) and level1.dtype == np.uint8
    assert level1.flags.c_contiguous and not level1.flags.writeable
    with pytest.raises(ValueError):
        level1[0, 0, 0] = 1
    progress = Progress()
    region = cache.read_region(big, 1, 20, 7, 145, 39, progress=progress)
    collected = progress.collected()
    assert collected.values() == {} and collected.count() is None, "nothing made"
    np.testing.assert_array_equal(region, level1[7:39, 20:145])
    assert not region.flags.writeable

    # In core every level is the decode's own, as read_image_rgb reads it.
    whole = read_image_rgb(small)
    np.testing.assert_array_equal(cache.read_level(small, 0), whole)
    np.testing.assert_array_equal(
        cache.read_region(small, 0, 3, 4, 50, 40), whole[4:40, 3:50]
    )
    level2 = cache.read_level(small, 2)
    assert level2.shape == (10, 15, 3)
    tile = cache.read_tile(small, 2, 0, 0)
    np.testing.assert_array_equal(tile, level2)
    assert not tile.flags.writeable


def test_reads_refuse_what_the_photograph_does_not_have(tmp_path):
    ws = _mipmap_workspace(tmp_path)
    small = _photograph(ws / "small.png", 60, 40)
    cache = PhotographCache(budget_bytes=0)
    levels = cache.layout(small).levels
    for read in (
        lambda: cache.read_level(small, levels),
        lambda: cache.read_region(small, 0, 0, 0, 61, 10),
        lambda: cache.read_region(small, 0, 5, 5, 5, 10),
        lambda: cache.read_tile(small, 0, 1, 0),
        lambda: cache.read_tile(small, 300, 0, 0),
    ):
        with pytest.raises(ValueError, match="small.png|past"):
            read()
    for read in (
        lambda: cache.read_level(small, -1),
        lambda: cache.read_tile(small, 0, 0, -1),
        lambda: cache.read_region(small, 0, -1, 0, 5, 5),
    ):
        with pytest.raises(ValueError, match="must be 0 or more"):
            read()
    with pytest.raises(TypeError):
        cache.read_level(small, "0")

    gone = ws / "gone.png"
    with pytest.raises(FileNotFoundError, match="gone.png"):
        cache.layout(gone)
    with pytest.raises(FileNotFoundError, match="gone.png"):
        cache.read_level(gone, 0)

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / ".sfm-workspace.json").write_text(
        json.dumps({"version": 2, "mipmap_options": {"jpeg_quality": "big"}})
    )
    photo = _photograph(broken / "a.png", 60, 40)
    with pytest.raises(RuntimeError, match="jpeg_quality"):
        cache.layout(photo)
    with pytest.raises(RuntimeError, match="jpeg_quality"):
        cache.read_tile(photo, 0, 0, 0)


class _Interrupted(Exception):
    """What the test's SIGINT handler raises in place of KeyboardInterrupt."""


def test_a_read_waiting_on_another_thread_s_build_answers_ctrl_c_before_it_ends(
    tmp_path,
):
    """A read of a photograph whose mipmap another thread is making in the
    same cache waits for that build, reporting nothing; it runs on a thread of
    its own, so SIGINT raised while it waits is answered before the build
    ends, rather than once it ends.

    Each trial reads a new noise photograph, 3000 x 2000 px, whose build takes
    a few tenths of a second, raises SIGINT from another thread 20 ms into
    the wait, and cancels the other thread's build once the waiting read has
    answered. A cancelled build whose waiting read raised the handler's
    exception shows that the read answered the signal before the build ended:
    a read that answered only once the build ended could never leave a build
    to cancel.

    A trial whose build was not cancelled says nothing about the wait, and is
    repeated, up to ten trials in all, until one build is cancelled. The
    binding answers within two 50 ms polls of the signal (the calling thread
    runs the signal handlers every 50 ms, and the waiting read looks at its
    cancel flag every 50 ms), but nothing bounds when a busy machine runs the
    timer and the polls: on three cores shared with other work, the timer has
    raised the signal only after the build ended and the read had its pixels,
    and the read has answered 1.5 s after the signal, and 0.8 s after the
    build ended though the handler ran before it ended. A build also checks
    for cancellation only between its stages, so on a fast machine it can
    finish its last stage before the cancel arrives even though the read
    answered in time. The handler is the test's own and ignores a signal
    raised once the read has answered, and the timer is joined before the
    handler is restored, so a late signal cannot stop the test session; every
    thread is joined with a timeout."""
    ws = _mipmap_workspace(tmp_path)
    trials = []
    for trial in range(10):
        how, answer, raised_at, answered_at, ended = _answer_while_another_builds(
            ws, trial
        )
        trials.append(
            (
                how,
                answer,
                round(answered_at - raised_at, 3),
                round(ended - raised_at, 3),
            )
        )
        if how == "cancelled":
            break
    assert trials[-1][:2] == ("cancelled", "interrupted"), (
        "no build was cancelled after its waiting read was interrupted; each "
        "trial's outcome, how its read answered, and the seconds from the "
        f"signal to the read's answer and to the build's end: {trials}"
    )


def _answer_while_another_builds(ws, trial):
    """Read a new noise photograph's level 3 on one thread, and the same
    level from this thread while that build runs, with SIGINT raised 20 ms
    into the wait. Return how the other build ended ("built" or
    "cancelled"), how this thread's read answered ("interrupted" when it
    raised the handler's exception, "read" when it returned the pixels before
    the signal), when the signal was raised, when the read answered and when
    the build ended."""
    import signal
    import threading
    import time

    rng = np.random.default_rng(trial + 1)
    path = ws / f"noise_{trial}.png"
    cv2.imwrite(str(path), rng.integers(0, 256, (2000, 3000, 3), dtype=np.uint8))
    cache = PhotographCache()
    builder = Progress()
    built_at = []
    raised = []
    answered = []

    def build():
        try:
            cache.read_level(path, 3, progress=builder)
            built_at.append(("built", time.perf_counter()))
        except InterruptedError:
            built_at.append(("cancelled", time.perf_counter()))

    def handler(signum, frame):
        # A timer that ran late raises the signal after the read answered;
        # it is ignored then, rather than raised from wherever the test is.
        if not answered:
            raise _Interrupted

    def fire():
        raised.append(time.perf_counter())
        signal.raise_signal(signal.SIGINT)

    other = threading.Thread(target=build)
    timer = threading.Timer(0.02, fire)
    previous = signal.signal(signal.SIGINT, handler)
    try:
        other.start()
        # The other read has reserved its build once the cache counts it.
        deadline = time.perf_counter() + 10
        while cache.stats()["build_reserved_bytes"] == 0:
            assert time.perf_counter() < deadline, "the build never started"
            time.sleep(0.001)
        timer.start()
        try:
            cache.read_level(path, 3)
        except _Interrupted:
            answered.append(("interrupted", time.perf_counter()))
        else:
            answered.append(("read", time.perf_counter()))
        builder.cancel()
        other.join(10)
        assert not other.is_alive()
    finally:
        # The signal is raised under the test's handler, however late.
        if timer.ident is not None:
            timer.join(10)
        signal.signal(signal.SIGINT, previous)
    assert not timer.is_alive()
    [(how, ended)] = built_at
    [(answer, answered_at)] = answered
    [raised_at] = raised
    return how, answer, raised_at, answered_at, ended
