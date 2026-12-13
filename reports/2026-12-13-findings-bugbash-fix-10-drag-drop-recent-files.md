# Findings: branch `bugbash-fix-10-drag-drop-recent-files`

Findings made while resolving finding 11 of
[2026-12-12-gui-bugbash.md](2026-12-12-gui-bugbash.md) (no drag-and-drop and no
recent files) on branch `bugbash-fix-10-drag-drop-recent-files`.

## Spec

### The UX spec lists the File menu as Open, Load Demo Data and Quit

**Location:** [`specs/gui/user-experience.md`](../specs/gui/user-experience.md)
§ "UI Controls", the paragraph after the HUD settings table: "**File** (Open /
Load Demo Data / Quit) is unchanged."

**Problem:** the File menu
([`crates/sfm-explorer/src/app/menu.rs`](../crates/sfm-explorer/src/app/menu.rs))
holds *Open...*, *Save*, *Save As...*, *Save As Minimal...*, *Save Patch...*,
*Close All*, *Load Demo Data...* and *Quit*. A reader of the UX spec is told
three of the eight, and "is unchanged" describes a past change rather than
what the menu is.

**Proposed fix:** list the menu's entries as they are, or point at the spec
that holds the File menu's saving entries ([`saving.md`](../specs/gui/saving.md))
rather than naming entries here.

**Effort:** small. **Risk:** low.
