# Findings: fix-1214b-31-ui-basic-first-launch

Findings made while giving `ui_basic`'s launch a budget of four of the viewer's
apply timeouts, on branch `fix-1214b-31-ui-basic-first-launch`, outside that
change.

## Hygiene

**What held up the start of the first viewer of one Windows CI job is not known**
- Location: the start of `sfm_explorer::run_with_args` and `App::open_window` in `crates/sfm-explorer/src/lib.rs`, before the GPU instance is created.
- Problem: in `ui-test-windows` job 152668431132 (run 49579938029, an AMD EPYC 9V45 host), the job's first viewer printed its MCP endpoint about 9.5 s after its spawn (two readiness polls of 30 s each preceded the failure) and began creating its wgpu instance (the first `wgpu_hal::vulkan` log line) 36.5 s after it, and had drawn no frame 69.6 s after it. On the same host the next viewer reached its wgpu instance about 1.6 s after its spawn and drew its first frame 21 s after it, and in the other 74 Windows jobs of 2026-12-13 to 2026-12-16 the first launch took 15.2 s or less. Between the endpoint and the GPU instance the GUI thread builds the event loop, the DirectManipulation manager and the fonts and creates the hidden window; the log does not say which of these took 27 s, or whether the host was stalled as a whole. The open of the file named on the command line runs on a worker and is not the cause.
- Proposed fix: read the `UIPROBE SLOW ... at=launch` lines the launch now prints, with the job's `UIENV` lines, over the next weeks of CI. If a slow start recurs on hosts that run the rest of the suite at normal speed, log the time of each startup step at `info` level so a log shows which one is slow.
- Effort: small to read the logs.
- Risk: low.
