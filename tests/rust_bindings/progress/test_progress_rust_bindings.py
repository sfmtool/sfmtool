# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`sfmtool.progress`: what a Python `Progress` delivers, keeps and stops.

The calls are made through `_replay`, the module's test-support binding, which
runs a Rust function that reports a scripted sequence through `run`, as a
binding's core call does: on the calling thread, or as tasks on the rayon pool
(`on_pool=True`).
"""

import json
import signal
import threading
import time
from pathlib import Path

import pytest

from sfmtool.progress import _replay
from sfmtool.progress import Collected, Count, Event, Phase, Progress, StageCount

ROOT = Path(__file__).resolve().parents[3]
READINGS = ROOT / "crates" / "sfmtool-progress" / "src" / "live_state_readings.json"


def _without_times(events):
    """The events with each `Leave`'s time set to zero, which no test can
    predict."""
    return [
        Event.Leave(e.phase, e.depth, 0.0, e.note) if isinstance(e, Event.Leave) else e
        for e in events
    ]


def _join(thread):
    """Wait for a helper thread, failing rather than hanging."""
    thread.join(timeout=30)
    assert not thread.is_alive(), "a helper thread did not finish"


# -- Delivery ----------------------------------------------------------------


def test_the_events_of_a_call_reach_on_event_in_the_order_reported():
    """Every event of one call reaches `on_event` once, in order, as the Rust
    sink received it; an event Python reports between calls goes to it at
    once."""
    seen = []
    progress = Progress(on_event=seen.append)
    script = [
        Event.Status("reading"),
        Event.Enter("solve", 0),
        Event.Count(1, 2, "round"),
        Event.Message("warn", 0, "a view was dropped"),
        Event.Value("cost", 2.5),
        Event.Leave("solve", 0, 0.0, "1 round"),
        Event.Fraction(1.0),
    ]
    assert _replay([script], progress) == len(script)
    assert _without_times(seen) == [
        Event.Status("reading"),
        Event.Enter("solve", 0),
        Event.Count(1, 2, "round"),
        # A count with a known total moves the bar.
        Event.Fraction(0.5),
        Event.Message("warn", 1, "a view was dropped"),
        Event.Value("cost", 2.5),
        Event.Leave("solve", 0, 0.0, "1 round"),
        Event.Fraction(1.0),
    ]
    progress.message("info", "between calls")
    assert seen[-1] == Event.Message("info", 0, "between calls")


def test_each_worker_s_events_arrive_in_the_order_it_reported_them():
    """Events reported on several rayon workers at once all arrive, and those
    of each worker in the order it reported them."""
    seen = []
    progress = Progress(on_event=seen.append)
    workers, each = 4, 300
    scripts = [
        [Event.Value(f"worker {w}", float(i)) for i in range(each)]
        for w in range(workers)
    ]
    assert _replay(scripts, progress, on_pool=True) == workers * each
    assert len(seen) == workers * each
    for w in range(workers):
        mine = [e.value for e in seen if e.name == f"worker {w}"]
        assert mine == [float(i) for i in range(each)]


def test_on_event_runs_on_the_thread_that_made_the_call():
    """The events of a call reported from rayon workers reach `on_event` on
    the thread that made the call, the main thread or another; an event
    Python reports reaches it on the reporting thread."""
    threads = []
    progress = Progress(on_event=lambda e: threads.append(threading.get_ident()))
    scripts = [[Event.Count(i, None, "item") for i in range(50)] for _ in range(4)]
    _replay(scripts, progress, on_pool=True)
    assert threads and set(threads) == {threading.get_ident()}

    threads.clear()
    caller = {}

    def call():
        caller["ident"] = threading.get_ident()
        _replay(scripts, progress, on_pool=True)
        progress.message("info", "from this thread too")

    thread = threading.Thread(target=call)
    thread.start()
    _join(thread)
    assert len(threads) == 4 * 50 + 1
    assert set(threads) == {caller["ident"]}
    assert caller["ident"] != threading.get_ident()


@pytest.mark.parametrize("how", ["polled", "a handler"])
def test_a_call_on_a_thread_of_its_own_returns_when_it_ends(how):
    """A call that runs on a thread of its own, while the calling thread
    waits for its events, returns when the call ends. Made on a helper
    thread and waited for with a timeout, so a wait that never ends fails
    this test rather than hanging the suite."""
    kwargs = (
        {"watch": "polled"}
        if how == "polled"
        else {"progress": Progress(on_event=lambda e: None)}
    )
    played = []

    def call():
        played.append(_replay([[Event.Count(1, None, "step")]], on_pool=True, **kwargs))

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive(), "the call did not return within 10 s"
    assert played == [1]


# -- What the collector keeps --------------------------------------------------


def _read(collected):
    """What `collected` reads, in the fixture's terms."""
    count = collected.count()
    return {
        "count": None if count is None else [count.done, count.total, count.unit],
        "counts": [
            [s.count.done, s.count.total, s.count.unit, s.under_way]
            for s in collected.counts()
        ],
        "fraction": collected.fraction(),
        "status": collected.status(),
    }


def _assert_reads(collected, expect, step):
    read = _read(collected)
    fraction, wanted = read.pop("fraction"), expect["fraction"]
    if wanted is None:
        assert fraction is None, step
    else:
        assert fraction == pytest.approx(wanted, abs=1e-6), step
    assert read == {k: v for k, v in expect.items() if k != "fraction"}, step


def test_collected_reads_what_the_viewer_s_collector_reads():
    """After each step of `live_state_readings.json`, `Collected.count()`, `counts()`,
    `fraction()` and `status()` read what the viewer's collector reads after
    the same step (`progress/tests.rs` in `sfm-explorer` checks it against
    the same file). The steps report through Python's own `Progress` and
    `Phase`, and then again through one binding call."""
    steps = json.loads(READINGS.read_text(encoding="utf-8"))["steps"]
    assert len(steps) > 10
    progress = Progress()
    open_phases = []
    for index, step in enumerate(steps):
        what = step["do"]
        top = open_phases[-1] if open_phases else progress
        if what[0] == "enter":
            phase = top.phase(what[1])
            phase.__enter__()
            open_phases.append(phase)
        elif what[0] == "leave":
            open_phases.pop().__exit__(None, None, None)
        elif what[0] == "abandon":
            open_phases.pop().abandon()
        elif what[0] == "count":
            top.count(*what[1:])
        elif what[0] == "fraction":
            top.set_fraction(what[1])
        else:
            assert what[0] == "status"
            top.set_status_message(what[1])
        _assert_reads(progress.collected(), step["expect"], index)
    assert not open_phases

    # The same steps reported by a binding's call, read when it returns.
    as_events = {
        "enter": lambda name: Event.Enter(name, 0),
        "leave": lambda: Event.Leave("", 0, 0.0, None),
        "abandon": lambda: ("abandon",),
        "count": lambda done, total, unit: Event.Count(done, total, unit),
        "fraction": lambda f: Event.Fraction(f),
        "status": lambda text: Event.Status(text),
    }
    script = [as_events[s["do"][0]](*s["do"][1:]) for s in steps]
    progress = Progress()
    _replay([script], progress)
    _assert_reads(progress.collected(), steps[-1]["expect"], "after the call")


def test_one_collected_holds_one_moment_while_a_call_runs():
    """A `Collected` taken while a call reports from a rayon worker reads one
    moment: the call reports `count(i, n)`, its fraction `i / n` and then
    `value("i", i)`, so in any one moment the value and the fraction trail
    the count by at most one. Read live, the value would run ahead of a count
    read before it.

    How many readings fall inside one call depends on how the threads are
    scheduled: on a loaded machine the call can end after one or two. So the
    call is repeated, each time with a new `Progress`, until at least three
    readings have been taken during calls, and every reading is checked."""
    n = 300_000
    wrong = []
    during = 0
    for _ in range(20):
        progress = Progress()
        during += _read_while_counting(progress, n, wrong)
        final = progress.collected()
        assert isinstance(final.count(), Count) and final.count().done == n
        assert final.values() == {"i": float(n)}
        if during >= 3:
            break

    assert wrong == []
    assert during >= 3, f"only {during} readings were taken during 20 calls"


def _read_while_counting(progress, n, wrong):
    """Run one call that counts to `n` under `progress` on the rayon pool
    while a thread reads `progress.collected()`; append every reading that
    is not one moment to `wrong`, and return how many readings fell inside
    the call."""
    during = 0
    running = threading.Event()
    stop = threading.Event()

    def poll():
        nonlocal during
        running.set()
        try:
            while not stop.is_set():
                # Give up the GIL and the rest of the time slice between
                # readings. A poller that spun would hold the collector's
                # lock most of the time and slow the call it watches; one
                # that slept for a set time would, on Windows, sleep a whole
                # timer tick (up to about 15 ms) and could take only one
                # reading while the call runs.
                time.sleep(0)
                collected = progress.collected()
                count = collected.count()
                if count is None:
                    if collected.values() or collected.fraction() is not None:
                        wrong.append(("before the first count", collected))
                    continue
                done = count.done
                value = collected.values().get("i", 0.0)
                # None between the first count and the fraction it reports.
                fraction = collected.fraction() or 0.0
                if not done - 1 <= value <= done:
                    wrong.append((done, value))
                if not (done - 1) / n - 1e-6 <= fraction <= done / n + 1e-6:
                    wrong.append((done, fraction))
                during += 0 < done < n
        except Exception as e:  # noqa: BLE001 - reported by the test below
            wrong.append(e)

    reader = threading.Thread(target=poll)
    reader.start()
    running.wait(timeout=10)
    try:
        _replay([[("counts", n, "i")]], progress, on_pool=True)
    finally:
        stop.set()
        _join(reader)
    return during


# -- Nesting, detail and the phase log ----------------------------------------


def test_a_split_of_a_phase_nests_a_call_s_events_under_it():
    """A call given a split of a phase reports one depth deeper than the
    phase's parent, with its fractions inside the split's range."""
    seen = []
    progress = Progress(on_event=seen.append)
    with progress.phase("embed") as embed:
        assert isinstance(embed, Phase) and isinstance(embed, Progress)
        read, refine = embed.split([1, 3])
        _replay([[Event.Fraction(1.0)]], read)
        _replay(
            [
                [
                    Event.Enter("refine", 0),
                    Event.Fraction(0.5),
                    Event.Leave("", 0, 0, None),
                ]
            ],
            refine,
        )
        evenly = embed.split_evenly(4)
        assert len(evenly) == 4
        evenly[2].set_fraction(1.0)
    assert _without_times(seen) == [
        Event.Enter("embed", 0),
        Event.Fraction(0.25),
        Event.Enter("refine", 1),
        Event.Fraction(0.625),
        Event.Leave("refine", 1, 0.0, None),
        Event.Fraction(0.75),
        Event.Leave("embed", 0, 0.0, None),
    ]
    assert progress.collected().fraction() == 0.75


def test_detail_phases_record_only_with_detail_on():
    """A detail phase records when the `Progress` is detailed, whether set
    by its maker or by `detailed`, and is inert otherwise, in Python and in
    a call."""
    progress = Progress()
    assert not progress.is_detailed
    with progress.detail_phase("python detail") as phase:
        assert not phase.is_recording
    _replay([[("detail_phase", "rust detail"), Event.Leave("", 0, 0, None)]], progress)
    assert progress.collected().phases() == []

    for detailed in (Progress(detailed=True), Progress().detailed(True)):
        assert detailed.is_detailed
        assert not detailed.detailed(False).is_detailed
        with detailed.detail_phase("python detail") as phase:
            assert phase.is_recording
            _replay(
                [[("detail_phase", "rust detail"), Event.Leave("", 0, 0, None)]],
                phase,
            )
        names = [(p.name, p.depth) for p in detailed.collected().phases()]
        assert names == [("python detail", 0), ("rust detail", 1)]


def test_the_phase_log_keeps_each_closed_phase_with_its_note_and_messages():
    progress = Progress()
    with progress.phase("solve") as solve:
        solve.message("info", "two rounds")
        for i in range(2):
            _replay(
                [
                    [
                        Event.Enter("round", 0),
                        ("sleep", 0.002),
                        Event.Message("warn", 0, f"round {i} slow"),
                        Event.Leave("", 0, 0, f"round {i}"),
                    ]
                ],
                solve,
            )
        abandoned = solve.phase("abandoned")
        abandoned.__enter__()
        abandoned.abandon()
        solve.note("done")
    phases = progress.collected().phases()
    assert [(p.name, p.depth, p.note) for p in phases] == [
        ("solve", 0, "done"),
        ("round", 1, "round 0"),
        ("round", 1, "round 1"),
    ]
    assert phases[0].messages == [("info", "two rounds")]
    assert phases[2].messages == [("warn", "round 1 slow")]
    assert phases[1].duration_s >= 0.001
    assert phases[0].duration_s >= phases[1].duration_s + phases[2].duration_s
    assert phases[0].start_s <= phases[1].start_s <= phases[2].start_s


def test_each_reading_has_the_phases_closed_by_then():
    """A reading taken after a phase closes has it, with the messages it
    gathered while open, and a reading taken before keeps what it had."""
    progress = Progress()
    with progress.phase("first"):
        pass
    before = progress.collected()
    with progress.phase("second") as second:
        assert [p.name for p in progress.collected().phases()] == ["first"]
        second.message("info", "inside")
        assert [p.name for p in progress.collected().phases()] == ["first"]
    after = progress.collected()
    assert [p.name for p in before.phases()] == ["first"]
    assert [(p.name, p.messages) for p in after.phases()] == [
        ("first", []),
        ("second", [("info", "inside")]),
    ]


def test_a_tapped_child_reports_to_its_tap_until_the_tap_forwards():
    """A tapped child's events go to its function in place of the
    operation's sink; what the function forwards reaches the operation."""
    seen, tapped_events = [], []
    progress = Progress(on_event=seen.append)

    def tap(event):
        tapped_events.append(event)
        if isinstance(event, Event.Count):
            progress.forward(event)

    child = progress.tapped(tap)
    _replay([[Event.Value("cost", 1.0), Event.Count(3, None, "it")]], child)
    assert tapped_events == [Event.Value("cost", 1.0), Event.Count(3, None, "it")]
    assert seen == [Event.Count(3, None, "it")]
    assert progress.collected().values() == {}
    assert progress.collected().count().done == 3


def test_a_silenced_child_reports_nothing_and_is_still_cancelled():
    seen = []
    progress = Progress(on_event=seen.append)
    quiet = progress.silenced()
    assert not quiet.wants("info") and progress.wants("warn")
    quiet.count(1, 2, "item")
    _replay([[Event.Message("info", 0, "unheard")]], quiet)
    assert seen == [] and progress.collected().count() is None
    progress.cancel()
    assert quiet.is_cancelled


# -- Stopping -----------------------------------------------------------------


def _counting(steps, pause_s=0.002):
    """A script of `steps` counts with a pause after each."""
    script = []
    for i in range(1, steps + 1):
        script += [Event.Count(i, steps, "step"), ("sleep", pause_s)]
    return script


def test_cancel_stops_a_call_and_the_progress_stays_cancelled():
    """`cancel()` from `on_event`, or from another thread, stops the call at
    its next check with `InterruptedError`; a cancelled `Progress` is not run
    again."""

    def stop_at_three(event):
        if isinstance(event, Event.Count) and event.done == 3:
            progress.cancel()

    # The handler runs when the calling thread wakes for the queued count,
    # however late that is, so the script waits after the count `3` until the
    # cancel arrives. With no cancel after 10 s it goes on, and the test fails
    # when the call returns.
    progress = Progress(on_event=stop_at_three)
    script = _counting(4)
    script.insert(6, ("wait_cancelled", 10.0))  # after the count 3 and its pause
    with pytest.raises(InterruptedError):
        _replay([script], progress)
    assert progress.collected().count().done == 3
    assert progress.is_cancelled
    with pytest.raises(InterruptedError):
        progress.check_cancel()
    with pytest.raises(InterruptedError):
        _replay([[]], progress.split([1])[0])

    other = Progress()
    other.check_cancel()

    def cancel_once_counting():
        # Cancel only once the call has reported a count, so the cancel
        # reaches a running call however late the call starts. With no count
        # after 10 s it cancels anyway, and the test fails on the count.
        deadline = time.monotonic() + 10
        while other.collected().count() is None and time.monotonic() < deadline:
            time.sleep(0.001)
        other.cancel()

    canceller = threading.Thread(target=cancel_once_counting)
    canceller.start()
    with pytest.raises(InterruptedError):
        _replay([_counting(2000)], other, on_pool=True)
    _join(canceller)
    assert other.collected().count().done < 2000


class _Raised(Exception):
    pass


def test_an_exception_from_on_event_stops_the_call_and_is_raised_from_it():
    """The handler's exception cancels the call and is raised from it once
    the call has stopped; no event is delivered after it."""
    seen = []

    def handler(event):
        seen.append(event)
        if isinstance(event, Event.Count) and event.done == 2:
            raise _Raised("from on_event")

    progress = Progress(on_event=handler)
    with pytest.raises(_Raised, match="from on_event"):
        _replay([_counting(200)], progress, on_pool=True)
    assert progress.is_cancelled
    assert seen[-1] == Event.Count(2, 200, "step")
    assert progress.collected().count().done < 200

    # Raised from a report Python makes, at once.
    progress = Progress(on_event=handler)
    with pytest.raises(_Raised):
        progress.count(2, None, "step")


class _Interrupted(Exception):
    """What the test's SIGINT handler raises in place of KeyboardInterrupt."""


@pytest.mark.parametrize(
    "how",
    ["none", "no handler", "silenced", "a handler", "polled"],
)
def test_ctrl_c_stops_a_call(how):
    """SIGINT raised while a call runs runs its handler on the main thread,
    which stops the call promptly and has its exception raised from it: at an
    event the call reports from the calling thread (with no `Progress`, one
    with no handler, or a silenced one, which reports nothing but is still
    watched), or every 50 ms while the call runs on a thread of its own (with
    a handler to deliver to, or `watch="polled"`, from the pool). The script
    would run for ten seconds or more."""
    progress = {
        "none": None,
        "no handler": Progress(),
        "silenced": Progress().silenced(),
        "a handler": Progress(on_event=lambda e: None),
        "polled": Progress(),
    }[how]
    on_pool = how in ("a handler", "polled")
    watch = "polled" if how == "polled" else "events"
    counted = how not in ("none", "silenced")

    def handler(signum, frame):
        raise _Interrupted

    def interrupt():
        if not counted:
            time.sleep(0.2)
        else:
            deadline = time.monotonic() + 10
            while progress.collected().count() is None and time.monotonic() < deadline:
                time.sleep(0.005)
        signal.raise_signal(signal.SIGINT)

    previous = signal.signal(signal.SIGINT, handler)
    try:
        thread = threading.Thread(target=interrupt)
        thread.start()
        started = time.monotonic()
        with pytest.raises(_Interrupted):
            _replay([_counting(2000, 0.005)], progress, on_pool=on_pool, watch=watch)
        took = time.monotonic() - started
        _join(thread)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert took < 5, f"the call ran {took:.1f} s after SIGINT"
    if progress is not None:
        assert progress.is_cancelled
    if counted:
        assert progress.collected().count().done < 2000


# -- Refusals -----------------------------------------------------------------


def test_misuse_raises_a_python_exception():
    progress = Progress()
    with pytest.raises(TypeError, match="callable"):
        Progress(on_event=3)
    with pytest.raises(TypeError, match="callable"):
        progress.tapped("not a function")
    with pytest.raises(ValueError, match="info"):
        progress.message("loud", "x")
    with pytest.raises(ValueError, match="info"):
        progress.wants("debug")
    with pytest.raises(ValueError, match="took_s"):
        progress.forward(Event.Leave("x", 0, -1.0, None))
    with pytest.raises(ValueError, match="info"):
        progress.forward(Event.Message("loud", 0, "x"))
    with pytest.raises(OverflowError):
        progress.count(-1, None, "x")

    phase = progress.phase("once")
    with pytest.raises(RuntimeError, match="not open"):
        phase.count(1, None, "x")
    with pytest.raises(RuntimeError, match="not open"):
        _replay([[]], phase)
    with pytest.raises(RuntimeError, match="never entered"):
        phase.__exit__(None, None, None)
    with phase:
        with pytest.raises(RuntimeError, match="entered once"):
            phase.__enter__()
        child = phase.split([1])[0]
    with pytest.raises(RuntimeError, match="closed already"):
        phase.__exit__(None, None, None)
    with pytest.raises(RuntimeError, match="not open"):
        phase.note("late")
    with pytest.raises(RuntimeError, match="not open"):
        phase.is_recording
    with pytest.raises(RuntimeError, match="has closed"):
        phase.set_fraction(0.5)
    # A child made inside the phase stands where it stood.
    child.set_fraction(1.0)
    assert progress.collected().fraction() == 1.0

    with pytest.raises(ValueError, match="closes a phase"):
        _replay([[Event.Leave("x", 0, 0, None)]])
    with pytest.raises(ValueError, match="unknown script step"):
        _replay([[("jump",)]])
    with pytest.raises(TypeError, match="script step"):
        _replay([[3]])
    with pytest.raises(ValueError, match="watch"):
        _replay([[]], watch="sometimes")
    with pytest.raises(ValueError, match="noop_sink"):
        _replay([[]], progress, noop_sink=True)


def test_reprs_name_what_they_hold():
    assert (
        repr(Event.Count(1, None, "it")) == "Event.Count(done=1, total=None, unit='it')"
    )
    progress = Progress()
    progress.count(2, 4, "it")
    collected = progress.collected()
    assert isinstance(collected, Collected)
    assert repr(collected.count()) == "Count(done=2, total=4, unit='it')"
    assert isinstance(collected.counts()[0], StageCount)
    assert "under_way=False" in repr(collected.counts()[0])


# -- What it costs --------------------------------------------------------------


def _best_of(repeats, call):
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - started)
    return best


def test_event_throughput_through_the_queue():
    """How many events a second reach a no-op `on_event` through the queue,
    against a Rust sink that does nothing and against the collector alone.
    Reports the rates; asserts only that every event was delivered and a
    loose floor."""
    n = 100_000
    events = 3 * n  # each step reports a count, its fraction and a value
    script = [[("counts", n, "item")]]
    delivered = 0

    def handler(event):
        nonlocal delivered
        delivered += 1

    noop = _best_of(3, lambda: _replay(script, noop_sink=True, on_pool=True))
    collector = _best_of(3, lambda: _replay(script, Progress(), on_pool=True))
    queued = _best_of(
        3, lambda: _replay(script, Progress(on_event=handler), on_pool=True)
    )
    assert delivered == 3 * events
    print(
        f"\nevents per second: no-op sink {events / noop:,.0f}, "
        f"collector {events / collector:,.0f}, "
        f"queue to a no-op on_event {events / queued:,.0f}"
    )
    assert events / queued > 50_000


def test_the_time_run_adds_to_a_call_that_returns_at_once():
    """What `run` adds to a call that reports nothing: on the calling thread
    and on a scoped thread of its own, against the same call made without
    `run`. Reports the median time per call. On a loaded machine a new
    thread can wait many milliseconds to be scheduled, so the only assertion
    is that the fastest call on a thread of its own returns well inside the
    50 ms the calling thread waits for events: the wait ends when the call
    does, not when the patience runs out."""

    def times(calls=300, **kwargs):
        taken = []
        for _ in range(calls):
            started = time.perf_counter()
            _replay([[]], **kwargs)
            taken.append(time.perf_counter() - started)
        return sorted(taken)

    def median(taken):
        return taken[len(taken) // 2]

    bare = times(noop_sink=True)
    here = times()
    here_progress = times(progress=Progress())
    # Fewer: under the parallel suite each can take ten milliseconds or more.
    thread = times(100, watch="polled")
    thread_handler = times(100, progress=Progress(on_event=lambda e: None))
    print(
        f"\nmedian per call: without run {median(bare) * 1e6:.1f} us; run on the "
        f"calling thread {median(here) * 1e6:.1f} us (with a Progress "
        f"{median(here_progress) * 1e6:.1f} us); run on a scoped thread "
        f"{median(thread) * 1e6:.1f} us (with a handler "
        f"{median(thread_handler) * 1e6:.1f} us)"
    )
    assert thread[0] < 0.025 and thread_handler[0] < 0.025
