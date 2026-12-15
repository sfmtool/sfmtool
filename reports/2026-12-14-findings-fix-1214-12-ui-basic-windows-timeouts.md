# Findings: fix-1214-12-ui-basic-windows-timeouts

Findings made while making `ui_basic` send a timed-out read call again and
wait longer for File > Quit, on branch `fix-1214-12-ui-basic-windows-timeouts`,
outside that change.

## Hygiene

**An input call that meets a slow frame still fails its test, and the cause of the slow frames is not settled**
- Location: `McpViewer::call` and `quit_menu_item_exits_the_process` in `crates/sfm-explorer/tests/ui_basic.rs`; the viewer's `APPLY_TIMEOUT` in `crates/sfm-explorer/src/mcp/server.rs`.
- Problem: `McpViewer::call` now sends a read-only call that the viewer timed out again, but sends an input call (`click`, `hover`, `drag`, `scroll`, `press_key`, `type_text`) and every write only once, since the GUI thread still applies a call whose caller stopped waiting. A frame of more than ten seconds during one of those still fails the test that made it. In the four `ui-test-windows` failures of 2026-12-10 to 2026-12-14 (jobs 148840892972, 151178450410, 151527953636, 151785315840), the two read calls that timed out came straight after the demo scene loaded, and the third failure was the process taking more than ten seconds to exit after File > Quit. All four ran on AMD EPYC 9V74 hosts. Of the 41 passing jobs whose logs were read, 7 ran on that CPU and 34 on others, so 4 of 11 jobs on it failed and none on any other. The logs give only each test's total call time, so they do not show which frame was slow or why: a frame slow on a host that is slow at times, and a wake that a frame missed until a later event, both fit them, though calls of 5 to 9 s in passing runs, which a missed wake would not produce, favour the first. Not confirmed by running on such a host.
- Proposed fix: read the `UIPROBE RESENT` lines this branch adds over the next few weeks of CI. A resent call whose `call_ms` varies past ten seconds says a frame was slow; one answered every time just after the viewer's ten seconds, with nothing to draw, says a wake was missed, which would be a viewer bug to fix in its event loop. If an input call is seen to time out, the harness could wait for a read to answer before each input call in the tests that load a scene, or the viewer's apply timeout could be raised, which is a maintainer's decision since agents wait on it too.
- Effort: small to read the logs; small to medium for either fix.
- Risk: low.
