# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Progress/timing helpers for long, GIL-releasing Rust passes.

Small, dependency-light utilities shared by the pipeline drivers (e.g.
:mod:`sfmtool._embed_patches`, :mod:`sfmtool._cluster_patches`): a
timed-step context manager for start/elapsed logging, and background pollers
that echo ``done/total`` while a counted pass runs, read from a
:class:`ProgressCounter`'s ``value`` or from the newest count a
:class:`sfmtool.progress.Progress` has collected.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any

from sfmtool._sfmtool import ProgressCounter


@contextmanager
def _timed_step(log: Any, label: str):
    """Log ``label`` at the start of a step and its elapsed wall time on
    completion, so each blocking Rust pass shows a start line (and a "done"
    line proving it advanced) rather than one silent block. A no-op when
    ``log`` is ``None``."""
    if log is None:
        yield
        return
    log(label)
    t0 = time.perf_counter()
    yield
    log(f"    ...done ({time.perf_counter() - t0:.1f}s)")


def _progress_poll_loop(
    log: Any,
    read: Any,
    total: int,
    stop: threading.Event,
    interval: float,
) -> None:
    """Until ``stop`` is set, every ``interval`` seconds read the current work
    count via ``read()`` and echo a ``done/total`` line through ``log``. Split
    out from :func:`_poll_progress` so the reporting logic is unit-testable with
    an injected ``read`` (the live path reads a :class:`ProgressCounter`)."""
    while not stop.wait(interval):
        done = read()
        # `done` can momentarily read 0 before the first patches finish, and
        # equal `total` just as the pass ends; only report genuine mid-pass
        # progress so we never print a redundant 0%/100% around the done line.
        if 0 < done < total:
            log(f"    {done}/{total} patches ({100 * done // total}%)")


@contextmanager
def _poll_progress(log: Any, total: int, *, interval: float = 5.0):
    """Yield a :class:`ProgressCounter` and, while the body runs, echo its
    ``value``/``total`` from a background thread every ``interval`` seconds.

    The counted Rust pass runs with the GIL released (``py.detach``), so the
    poller thread can read the shared counter and report intra-pass progress
    that would otherwise be one opaque blocking step. Yields ``None`` (no
    counter) when ``log`` is ``None`` or ``total`` is trivial, so the caller
    passes ``progress=None`` and the pass runs uninstrumented."""
    if log is None or total <= 0:
        yield None
        return
    counter = ProgressCounter()
    stop = threading.Event()
    poller = threading.Thread(
        target=_progress_poll_loop,
        args=(log, lambda: counter.value, total, stop, interval),
        daemon=True,
    )
    poller.start()
    try:
        yield counter
    finally:
        stop.set()
        poller.join(timeout=interval)


@contextmanager
def _poll_count(
    log: Any, total: int, *, unit: str | None = None, interval: float = 5.0
):
    """Yield a :class:`sfmtool.progress.Progress` and, while the body runs,
    echo the newest count it has collected against ``total`` from a
    background thread every ``interval`` seconds, in the words and at the
    rate of :func:`_poll_progress`.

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
