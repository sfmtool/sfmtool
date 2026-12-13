# Findings: branch `bugbash-fix-02-close-unsaved`

Findings made while resolving finding 2 of
[2026-12-12-gui-bugbash.md](2026-12-12-gui-bugbash.md) (`close_reconstruction`
discards unsaved changes without a refusal) on branch
`bugbash-fix-02-close-unsaved`.

## Spec

### The docs site's MCP reference has no description for the `close` kind

**Location:** `scripts/generate_mcp_reference.py` in
[sfmtool/sfmtool.github.io](https://github.com/sfmtool/sfmtool.github.io),
its `KINDS` table, and the page it writes, `docs/reference/mcp.md`.

**Problem:** this branch gives `close_reconstruction` a kind of its own,
`ToolKind::Close`, which `sfmtool.explorer.tool_catalog` reports as `"close"`,
so that the tool is annotated `destructiveHint: true` as `quit` is. The
generator stops with "no description for kind 'close'" on a kind its `KINDS`
table does not list, so the docs site's next build against an `sfmtool` with
this change fails until the table has a row for it. The page also still lists
`close_reconstruction` as a `write` tool with the old description and no
`force_close_no_confirmation_no_save` argument. Not confirmed by running the
generator against this branch's extension.

**Proposed fix:** add `"close": "unloads reconstructions"` to `KINDS`, in the
order the kinds are listed, and regenerate `docs/reference/mcp.md` once the
docs site's `sfmtool` carries this change, in a PR to that repository.

**Effort:** small. **Risk:** low.
