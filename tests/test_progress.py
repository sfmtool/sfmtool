# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the progress-polling instrumentation (``sfmtool._progress``)."""

from __future__ import annotations

import threading

from sfmtool._progress import _poll_count, _poll_progress, _progress_poll_loop
from sfmtool import ProgressCounter
from sfmtool.progress import Progress


def _run_poll_once(value: int, total: int) -> list[str]:
    """Drive ``_progress_poll_loop`` through exactly one iteration reading
    ``value``, and return the lines it logged."""
    lines: list[str] = []
    stop = threading.Event()

    def read() -> int:
        stop.set()  # end the loop after this single iteration
        return value

    _progress_poll_loop(lines.append, read, total, stop, 0.0)
    return lines


def test_progress_poll_loop_reports_midpass_value():
    """A count strictly between 0 and total is reported as a done/total line."""
    assert _run_poll_once(500, 1000) == ["    500/1000 patches (50%)"]


def test_progress_poll_loop_skips_zero_and_complete():
    """A 0 count (nothing done yet) and a full count (pass ending) are both
    suppressed, so the poller never prints a redundant 0%/100% line."""
    assert _run_poll_once(0, 1000) == []
    assert _run_poll_once(1000, 1000) == []


def test_poll_progress_uninstrumented_when_no_log_or_trivial_total():
    """``_poll_progress`` yields ``None`` (so the caller passes
    ``progress=None``) when there is no log sink or no work to report."""
    with _poll_progress(None, 100) as counter:
        assert counter is None
    with _poll_progress(lambda _s: None, 0) as counter:
        assert counter is None


def test_poll_progress_yields_counter_and_emits_nothing_for_fast_body():
    """With a log sink and real work, ``_poll_progress`` yields a live
    ``ProgressCounter``; a body that finishes before the poll interval logs
    nothing (fast passes stay quiet)."""
    lines: list[str] = []
    with _poll_progress(lines.append, 100, interval=3600) as counter:
        assert isinstance(counter, ProgressCounter)
        assert counter.value == 0
    assert lines == []


def test_progress_counter_starts_at_zero_and_resets():
    counter = ProgressCounter()
    assert counter.value == 0
    counter.reset()
    assert counter.value == 0


def test_poll_count_uninstrumented_when_no_log_or_trivial_total():
    """``_poll_count`` yields ``None`` (so the caller passes
    ``progress=None``) when there is no log sink or no work to report."""
    with _poll_count(None, 100) as progress:
        assert progress is None
    with _poll_count(lambda _s: None, 0) as progress:
        assert progress is None


class _Lines:
    """A log that keeps its lines and lets a test wait for the next one."""

    def __init__(self):
        self.lines: list[str] = []
        self._cond = threading.Condition()

    def __call__(self, line: str) -> None:
        with self._cond:
            self.lines.append(line)
            self._cond.notify_all()

    def next(self) -> str:
        """The first line logged from now on."""
        with self._cond:
            n = len(self.lines)
            assert self._cond.wait_for(lambda: len(self.lines) > n, timeout=10)
            return self.lines[n]


def test_poll_count_echoes_the_newest_count_of_its_unit():
    """The poller echoes, in ``_poll_progress``' words, the newest count the
    ``Progress`` it yields has collected, and with ``unit`` keeps the last
    count of that unit while something else is counted."""
    log = _Lines()
    with _poll_count(log, 4, unit="points", interval=0.01) as progress:
        assert isinstance(progress, Progress)
        progress.count(1, 4, "points")
        assert log.next() == "    1/4 patches (25%)"
        progress.count(2, 4, "points")
        while log.next() != "    2/4 patches (50%)":
            pass
        progress.count(1, 9, "patches")
        # Every line after it still reads the last count of points.
        for _ in range(3):
            assert log.next() == "    2/4 patches (50%)"


def test_ws_echo_progress_echoes_each_change_of_its_reading(monkeypatch):
    """``sfm ws``'s poller echoes how far the current step has got when it
    has changed, and with ``_mipmaps_made`` the mipmaps made, from what the
    ``Progress`` it yields has collected."""
    from sfmtool._commands import ws

    log = _Lines()
    monkeypatch.setattr(ws.click, "echo", log)
    with ws._echo_progress(interval=0.01) as progress:
        progress.count(3, None, "folder")
        assert log.next() == "  ... 3 done in the current step"
        progress.count(1, 2, "file")
        assert log.next() == "  ... 1 done in the current step"
    with ws._echo_progress(ws._mipmaps_made, interval=0.01) as progress:
        progress.count(5, 9, "images")
        progress.value("mipmaps_made", 2.0)
        assert log.next() == "  ... 2 done in the current step"
