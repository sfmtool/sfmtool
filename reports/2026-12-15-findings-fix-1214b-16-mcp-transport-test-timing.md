# Findings: fix-1214b-16-mcp-transport-test-timing

Findings made while moving the fixture build out of the timed window of the
MCP transport tests on the branch `fix-1214b-16-mcp-transport-test-timing`.
The finding below is outside that change.

## Hygiene

**The transport tests' client gives up before the server's apply timeout**

- **Location:** `crates/sfm-explorer/src/mcp/tests/server.rs`, `post`
  (`set_read_timeout(Some(Duration::from_secs(20)))`), against
  `APPLY_TIMEOUT` in `crates/sfm-explorer/src/mcp/server.rs` (30 s since
  #1677).
- **Problem:** the hand-written client in the transport tests stops reading
  after 20 seconds, and the server answers a call the GUI thread has not
  applied only after 30. A slow call in those tests therefore fails as
  `the response is readable` with an I/O timeout, rather than with the
  server's "The viewer did not answer within 30 seconds" message that the
  read timeout was presumably chosen to let through when the server's limit
  was 10 seconds.
- **Proposed fix:** set the client's read timeout above `APPLY_TIMEOUT`, for
  example by deriving it from that constant (made `pub(super)` or read
  through a test-only accessor) plus a margin, so the server's own message is
  what a slow call reports.
- **Effort:** small. **Risk:** low.
