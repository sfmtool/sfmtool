# Findings: fix-1214-12-ui-basic-windows-timeouts

Findings made while making `ui_basic` send a timed-out read call again and
wait longer for File > Quit, on branch `fix-1214-12-ui-basic-windows-timeouts`,
outside that change.

## Hygiene

**The cause of the slow frames on CI's Windows runners is not settled**
- Location: the `UIPROBE SLOW` line of `McpViewer::call` in `crates/sfm-explorer/tests/ui_basic.rs`; the viewer's event loop and `APPLY_TIMEOUT` in `crates/sfm-explorer/src/mcp/server.rs`.
- Problem: in the four `ui-test-windows` failures of 2026-12-10 to 2026-12-14 (jobs 148840892972, 151178450410, 151527953636, 151785315840), two calls straight after the demo scene loaded met the viewer's apply timeout, then ten seconds, and once the process took more than ten seconds to exit after File > Quit. All four ran on AMD EPYC 9V74 hosts: of the 41 passing jobs whose logs were read, 7 ran on that CPU and 34 on others, so 4 of 11 jobs on it failed and none on any other. The apply timeout is now 30 s and the Quit wait 60 s, so such a frame no longer fails a test, but the logs gave only each test's total call time, so they did not show which frame was slow or why: a frame slow on a host that is slow at times, and a wake that a frame missed until a later event, both fit them, though calls of 5 to 9 s in passing runs, which a missed wake would not produce, favour the first. Not confirmed by running on such a host.
- Proposed fix: read the `UIPROBE SLOW` lines, which name the test, the tool and the `call_ms` of each call of 5 s or more, over the next few weeks of CI. Slow calls whose `call_ms` spreads out and is answered say frames are slow; a call that fails at the apply timeout with nothing to draw, in a test that otherwise runs fast, says a wake was missed, which would be a viewer bug to fix in its event loop.
- Effort: small to read the logs.
- Risk: low.
