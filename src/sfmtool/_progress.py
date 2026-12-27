# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""How the command line prints what a :class:`sfmtool.progress.Progress`
reports.

:class:`_StageEcho` is the ``on_event`` handler ``sfm embed-patches`` gives
the ``Progress`` it passes :func:`sfmtool._embed_patches.embed_patches`: it
prints each stage as it starts and the time it took, the run's messages, and
every 5 s how far the stage's kernel has got. :func:`_poll_count` echoes the
same ``done/total`` line while one binding call runs, from the newest count
the ``Progress`` it yields has collected, and :func:`_poll_counts` does so for
a body that counts several units, each against the total it was counted with.
"""

from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from typing import Any

from sfmtool.progress import Event


def _log_count(log: Any, done: int, total: int, unit: str = "patches") -> None:
    """Echo ``done`` of ``total`` as ``    done/total patches (percent%)``,
    with ``unit`` in place of ``patches`` where one is given, when it is
    strictly between 0 and ``total``.
    A count can read 0 before the first item finishes and equal ``total``
    just as the pass ends; only genuine mid-pass progress is echoed, so no
    redundant 0%/100% line prints around a stage's done line."""
    if 0 < done < total:
        log(f"    {done}/{total} {unit} ({100 * done // total}%)")


def _progress_poll_loop(
    log: Any,
    read: Any,
    total: int,
    stop: threading.Event,
    interval: float,
) -> None:
    """Until ``stop`` is set, every ``interval`` seconds read the current work
    count via ``read()`` and echo a ``done/total`` line through ``log``. Split
    out from :func:`_poll_count` so the reporting logic is unit-testable with
    an injected ``read`` (the live path reads a ``Progress``'s collected
    count)."""
    while not stop.wait(interval):
        _log_count(log, read(), total)


@contextmanager
def _poll_count(
    log: Any, total: int, *, unit: str | None = None, interval: float = 5.0
):
    """Yield a :class:`sfmtool.progress.Progress` and, while the body runs,
    echo the newest count it has collected against ``total`` from a
    background thread every ``interval`` seconds, as
    ``    done/total patches (percent%)``, whatever the unit counted.

    The binding the body calls runs with the GIL released, so the poller
    thread reads ``progress.collected()`` while it runs. With ``unit``, only a
    count of that unit is read, and the line keeps the last one while the
    call counts something else. Yields ``None`` (no ``Progress``) when
    ``log`` is ``None`` or ``total`` is trivial, so the caller passes
    ``progress=None``."""
    if log is None or total <= 0:
        yield None
        return
    from sfmtool.progress import Progress

    progress = Progress()
    last = 0

    def read() -> int:
        nonlocal last
        count = progress.collected().count()
        if count is not None and (unit is None or count.unit == unit):
            last = count.done
        return last

    stop = threading.Event()
    poller = threading.Thread(
        target=_progress_poll_loop,
        args=(log, read, total, stop, interval),
        daemon=True,
    )
    poller.start()
    try:
        yield progress
    finally:
        stop.set()
        poller.join(timeout=interval)


@contextmanager
def _poll_counts(log: Any, *, interval: float = 5.0, on_event: Any = None):
    """Yield a :class:`sfmtool.progress.Progress` and, while the body runs,
    echo the newest count it has collected from a background thread every
    ``interval`` seconds, against the total and in the unit it was reported
    with: ``    12/85 images (14%)``.

    For a call that is usually quick and counts more than one unit, such as
    the ``images`` whose ``.sift`` files it reads and then the ``points`` it
    scores: a body that ends within ``interval`` prints nothing. ``on_event`` is
    the ``Progress``'s own, for a caller that prints more than the counts."""
    from sfmtool.progress import Progress

    progress = Progress(on_event=on_event)
    stop = threading.Event()

    def poll() -> None:
        while not stop.wait(interval):
            count = progress.collected().count()
            if count is not None and count.total is not None:
                _log_count(log, count.done, count.total, count.unit)

    poller = threading.Thread(target=poll, daemon=True)
    poller.start()
    try:
        yield progress
    finally:
        stop.set()
        poller.join(timeout=interval)


class _StageEcho:
    """The ``on_event`` handler that prints a pipeline function's stages, the
    phases it opens at the top of the ``Progress`` it is given (depth 0):

    - at a stage's start, ``  <stage>...``;
    - at its end, ``    ...done (<seconds>s)``, then ``  <note>`` when the
      stage has a note;
    - each message reported at the top, ``  <text>``;
    - every ``interval`` seconds while a stage runs, from a thread of its
      own, the newest count of the first unit counted in the stage, through
      :func:`_log_count`. A later count of another unit, such as a patch
      count a normal refinement reports after counting its points, does not
      replace it. The line says ``patches`` whatever the unit counted, or,
      with ``own_units``, the unit's own name.

    Events deeper than the top, the phases and messages of the kernels a
    stage calls, print nothing. A stage that ends by an exception prints no
    done line and no note, since it did not finish. Its phase still reports
    its end, from the ``with`` block's exit while that exception is raised,
    so the handler tells such an end by the exception being handled
    (``sys.exception()``) differing from the one at the stage's start, and
    its caller ends that stage's count with :meth:`stop`."""

    def __init__(self, log: Any, *, interval: float = 5.0, own_units: bool = False):
        self._log = log
        self._interval = interval
        self._own_units = own_units
        self._stop: threading.Event | None = None
        self._poller: threading.Thread | None = None
        self._unit: str | None = None
        self._count: tuple[int, int] | None = None
        self._raising_at_start: BaseException | None = None

    def __call__(self, event: Event) -> None:
        match event:
            case Event.Enter(phase=name, depth=0):
                self._log(f"  {name}...")
                self._raising_at_start = sys.exception()
                self._start()
            case Event.Leave(depth=0, took_s=took, note=note):
                self._end()
                if sys.exception() is not self._raising_at_start:
                    return
                self._log(f"    ...done ({took:.1f}s)")
                if note is not None:
                    self._log(f"  {note}")
            case Event.Message(depth=0, text=text):
                self._log(f"  {text}")
            case Event.Count(done=done, total=total, unit=unit) if self._stop:
                if self._unit is None:
                    self._unit = unit
                if unit == self._unit and total is not None:
                    self._count = (done, total)

    def _start(self) -> None:
        """Start a stage's poller, which echoes its count until :meth:`_end`."""
        self._end()
        self._unit = None
        self._count = None
        stop = threading.Event()

        def poll() -> None:
            while not stop.wait(self._interval):
                count = self._count
                if count is not None:
                    unit = self._unit if self._own_units else "patches"
                    _log_count(self._log, *count, unit)

        self._stop = stop
        self._poller = threading.Thread(target=poll, daemon=True)
        self._poller.start()

    def stop(self) -> None:
        """End the count of a stage that is still open, for a caller whose
        run may have ended without reporting the stage's end."""
        self._end()

    def _end(self) -> None:
        """Stop the running stage's poller, if there is one."""
        if self._stop is not None:
            self._stop.set()
            self._poller.join(timeout=self._interval)
        self._stop = None
        self._poller = None
