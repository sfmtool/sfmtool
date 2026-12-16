# Findings: branch `fix-1214b-08-ux-file-menu-spec`

Findings made while correcting the File menu sentence and the touchpad counter
sentence of [`specs/gui/user-experience.md`](../specs/gui/user-experience.md)
on branch `fix-1214b-08-ux-file-menu-spec`.

## Spec

### The viewport HUD spec says the menu bar keeps only File, with three entries

**Location:** [`specs/gui/viewport-hud.md`](../specs/gui/viewport-hud.md)
§ "Motivation", line 38: "**Stays in the menu bar** — File (Open / Load Demo
Data / Quit), and nothing else."

**Problem:** the menu bar
([`crates/sfm-explorer/src/app/menu.rs`](../crates/sfm-explorer/src/app/menu.rs))
holds File, Edit, Go and Panels, and File holds eight entries (*Open...*,
*Save*, *Save As...*, *Save As Minimal...*, *Save Patch...*, *Close All*,
*Load Demo Data...*, *Quit*). The replacement sentence that
[2026-12-08-spec-audit.md](2026-12-08-spec-audit.md) § "3. Spec shape"
proposes for this section's work-order residue, "the menu bar holds only
File", is wrong for the same reason.

**Proposed fix:** when the section's residue is rewritten, say that the HUD
holds every display control of the 3D viewport and that the menu bar holds no
View menu, and point at
[`user-experience.md`](../specs/gui/user-experience.md) § "UI Controls" for the
menus rather than listing them here.

**Effort:** small. **Risk:** low.

### The Edit menu table lists six actions; the menu has seven

**Location:** [`specs/gui/edit-history.md`](../specs/gui/edit-history.md)
§ "The Edit menu and its shortcuts": "The menu bar's **Edit** menu, in
[app.rs](../crates/sfm-explorer/src/app.rs), holds the six actions".

**Problem:** the Edit menu, in
[`crates/sfm-explorer/src/app/menu.rs`](../crates/sfm-explorer/src/app/menu.rs)
rather than `app.rs`, also holds *Switch Camera Model…*, after a separator,
greyed with the camera model proposal's refusal when no camera or image is
selected or the proposal cannot open. The table has no row for it.

**Proposed fix:** link `app/menu.rs`, say seven actions, and add a row for
*Switch Camera Model…* with a link to
[`edits/switch-camera-model.md`](../specs/gui/edits/switch-camera-model.md).

**Effort:** small. **Risk:** low.
