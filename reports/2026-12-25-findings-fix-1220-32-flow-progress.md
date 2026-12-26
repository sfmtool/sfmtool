# Findings: fix-1220-32-flow-progress

Findings made while giving the optical flow functions a progress count and the
Python ones a `progress`, on branch `fix-1220-32-flow-progress`, outside that
change.

## Hygiene

**The Python loops over many optical flows take no `progress`**

- **Location:** `flow_match_sequential` in
  [`src/sfmtool/feature_match/_flow_matching.py`](../src/sfmtool/feature_match/_flow_matching.py)
  and `analyze_image_sequence` in
  [`src/sfmtool/motion/image_sequence.py`](../src/sfmtool/motion/image_sequence.py).
- **Problem:** Both loop over the images of a sequence and call flow functions
  that take a `progress`, but take none themselves, as
  [STANDARDS.md § "Long-running functions take a Progress"](../specs/STANDARDS.md#long-running-functions-take-a-progress)
  asks. A Python caller can neither read how far they are nor stop them from
  another thread; they print a line per image pair or sample point instead.
  `flow_match_sequential` also computes each flow on a background thread,
  where Python runs no signal handler. A Ctrl+C on the main thread raises
  `KeyboardInterrupt` there, but the flow under way runs to its end before the
  process can exit. In a script that ran a flow of a 3840 × 3840 pair the same
  way, on a `ThreadPoolExecutor`, the worker ended 4.7 s after the interrupt
  on a busy machine. The drawing function in
  [`src/sfmtool/visualization/_flow_display.py`](../src/sfmtool/visualization/_flow_display.py)
  that `sfm flow` calls computes one flow and takes no `progress` either;
  Ctrl+C stops it, since it runs on the main thread.
- **Proposed fix:** a keyword-only `progress=None` on each, with a count of
  the images done, `progress.check_cancel()` in the loop and
  `progress.silenced()` passed to each flow, so that a flow's count of pixels
  does not replace the loop's. `flow_match_sequential` also cancels the flow
  under way when its loop ends by an exception.
- **Effort:** small to medium; neither command makes a `Progress` now, so what
  they print from it has to be decided too.
- **Risk:** low; the flows and matches do not change.
