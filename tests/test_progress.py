# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the progress-polling instrumentation (``sfmtool._progress``)."""

from __future__ import annotations

import re
import threading

from sfmtool._progress import (
    _poll_count,
    _poll_counts,
    _progress_poll_loop,
    _StageEcho,
)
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


def test_poll_count_uninstrumented_when_no_log_or_trivial_total():
    """``_poll_count`` yields ``None`` (so the caller passes
    ``progress=None``) when there is no log sink or no work to report."""
    with _poll_count(None, 100) as progress:
        assert progress is None
    with _poll_count(lambda _s: None, 0) as progress:
        assert progress is None


def test_poll_count_yields_a_progress_and_emits_nothing_for_fast_body():
    """With a log sink and real work, ``_poll_count`` yields a ``Progress``
    with nothing counted yet; a body that finishes before the poll interval
    logs nothing (fast passes stay quiet)."""
    lines: list[str] = []
    with _poll_count(lines.append, 100, interval=3600) as progress:
        assert isinstance(progress, Progress)
        assert progress.collected().count() is None
        progress.count(50, 100, "patches")
    assert lines == []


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
    """The poller echoes, as ``done/total patches (percent%)``, the newest count the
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


def test_poll_counts_echoes_the_newest_count_of_any_unit():
    """``_poll_counts`` echoes the newest count against its own total and in
    its own unit, whichever unit is being counted, and a body that ends within
    the interval prints nothing."""
    log = _Lines()
    with _poll_counts(log, interval=0.01) as progress:
        assert isinstance(progress, Progress)
        progress.count(1, 4, "images")
        assert log.next() == "    1/4 images (25%)"
        progress.count(3, 6, "points")
        while (line := log.next()) != "    3/6 points (50%)":
            assert line == "    1/4 images (25%)"
        for _ in range(3):
            assert log.next() == "    3/6 points (50%)"

    lines: list[str] = []
    with _poll_counts(lines.append) as progress:
        progress.count(1, 4, "images")
    assert lines == []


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


def test_stage_echo_prints_stages_messages_and_the_stage_count():
    """``_StageEcho`` prints a top-level stage's name as it starts, its time
    and note as it ends and each top-level message, and while a stage runs
    echoes the newest count of the first unit counted in it; a deeper phase
    or message prints nothing, and a count of another unit does not replace
    the stage's."""
    log = _Lines()
    progress = Progress(on_event=_StageEcho(log, interval=0.01))
    with progress.phase("round 1/2: refining normals (4 pts)") as stage:
        assert log.lines == ["  round 1/2: refining normals (4 pts)..."]
        stage.count(2, 4, "points")
        assert log.next() == "    2/4 patches (50%)"
        stage.count(1, 9, "patches")
        with stage.phase("refine normals") as inner:
            inner.message("info", "a kernel's own message")
        for _ in range(3):
            assert log.next() == "    2/4 patches (50%)"
        stage.note("round 1/2: turned 3 of 4 normals")
    progress.message("info", "round 1/2: normal Δ 1.000°")
    # A stage with no count echoes no count line, and has no note line.
    with progress.phase("compacting survivors into embedded_patches"):
        pass
    tail = log.lines[log.lines.index("  round 1/2: refining normals (4 pts)...") + 1 :]
    tail = [line for line in tail if line != "    2/4 patches (50%)"]
    assert re.fullmatch(r"    \.\.\.done \(\d+\.\ds\)", tail[0]), tail
    assert re.fullmatch(r"    \.\.\.done \(\d+\.\ds\)", tail[4]), tail
    assert tail[1:4] + tail[5:] == [
        "  round 1/2: turned 3 of 4 normals",
        "  round 1/2: normal Δ 1.000°",
        "  compacting survivors into embedded_patches...",
    ]
    assert not any("kernel" in line or "refine normals" in line for line in log.lines)


def test_stage_echo_with_own_units_names_the_unit_counted():
    """With ``own_units`` the count line names the stage's unit in place of
    ``patches``, each stage's own."""
    log = _Lines()
    progress = Progress(on_event=_StageEcho(log, interval=0.01, own_units=True))
    with progress.phase("find sites") as stage:
        stage.count(2, 4, "pairs")
        assert log.next() == "    2/4 pairs (50%)"
    with progress.phase("measure fill-ins") as stage:
        stage.count(1, 3, "sites")
        assert log.next() == "    1/3 sites (33%)"


def test_stage_echo_stop_ends_the_count_of_a_stage_left_open():
    """``stop`` ends the poller of a stage whose end was never reported, and
    is harmless with no stage open."""
    lines: list[str] = []
    echo = _StageEcho(lines.append, interval=3600)
    echo.stop()
    progress = Progress(on_event=echo)
    stage = progress.phase("stage").__enter__()
    stage.count(1, 2, "patches")
    poller = echo._poller
    assert poller is not None and poller.is_alive()
    echo.stop()
    assert echo._poller is None
    assert not poller.is_alive()
    assert lines == ["  stage..."]


def test_stage_echo_waits_an_interval_before_its_first_count_line():
    """A stage shorter than the interval prints no count line, and the
    poller stops with the stage."""
    lines: list[str] = []
    echo = _StageEcho(lines.append, interval=3600)
    progress = Progress(on_event=echo)
    with progress.phase("stage") as stage:
        stage.count(1, 2, "patches")
    assert lines[0] == "  stage..."
    assert len(lines) == 2 and lines[1].startswith("    ...done (")
    assert echo._poller is None


def test_stage_echo_prints_no_done_line_for_a_stage_that_raised():
    """A stage ended by an exception prints neither a done line nor its
    note, and its poller stops; a stage run while an earlier exception is
    being handled, which finishes, prints both."""
    lines: list[str] = []
    echo = _StageEcho(lines.append, interval=3600)
    progress = Progress(on_event=echo)
    try:
        with progress.phase("failing stage") as stage:
            stage.note("a note")
            raise ValueError("the stage failed")
    except ValueError:
        assert lines == ["  failing stage..."]
        assert echo._poller is None
        with progress.phase("stage in an except block") as stage:
            stage.note("its note")
    assert lines[1] == "  stage in an except block..."
    assert lines[2].startswith("    ...done (")
    assert lines[3:] == ["  its note"]
