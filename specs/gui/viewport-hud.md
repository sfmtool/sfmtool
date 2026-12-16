# Viewport HUD

The 3D viewport's display controls sit on a heads-up display drawn inside the
viewport itself: a translucent, collapsible panel of toggles and sliders for
what gets drawn (points, frustums, patches, the grid), how large it is drawn,
and how the camera behaves. Keeping them over the scene they affect means a
tune-until-it-looks-right adjustment never costs a round trip to the menu bar,
and it leaves the window's menu bar with no View menu at all.

---

## Motivation

Every control that used to sit in the View menu (`app.rs`) is 3D-viewport
state. None of it affects the Image Browser, Image Detail, or Track View. Two problems followed from housing it in an app-global menu:

1. **It contradicts the panel model.** The dock already establishes that a
   panel owns its own controls: Image Detail has an overlay/filter toolbar
   (`dock.rs::show_overlay_toolbar`), Image Browser has a playback minibar. The
   3D Viewer is the only panel that outsources its display controls.

2. **It breaks the tuning loop.** Point size, patch opacity, length scale and
   FOV are all tune-until-it-looks-right sliders. The menu popup is anchored to
   the top-left menu bar — far from where you are looking, and covering the
   viewport while you drag. Each adjustment costs a menu round-trip.

---

## Scope

**Moved to the HUD** — all twelve former View-menu controls, plus the four
parameters that were plumbed to the GPU but had no widget at all
(`edl_line_thickness`, `frustum_size_multiplier`, `target_size_multiplier`,
`target_fog_multiplier`), plus the two previously unbuilt point-cloud controls
(["Show points at infinity" toggle and count
readout](point-cloud-rendering.md#ui--shipped)).

**Stays in the menu bar** — File (Open / Load Demo Data / Quit), and nothing
else. With the display controls gone there is no app-global *viewport* state
left for a **View** menu to hold, so it is deleted rather than repurposed. A
menu kept alive for one synthetic entry is worse than no menu. (What later
turned out to be app-global about the window is which panels are in it, and
that is a **Panels** menu of its own — [panel-layout.md](panel-layout.md) — not
a View menu revived.)

**Out of scope** — the Image Detail and Image Browser toolbars. They already
follow the panel-owns-its-controls rule and are not touched.

---

## Layout

The HUD lives in [hud.rs](../../crates/sfm-explorer/src/viewer_3d/hud.rs), with
tests in [hud/tests.rs](../../crates/sfm-explorer/src/viewer_3d/hud/tests.rs).

The HUD is **collapsed by default**, to a single gear glyph, so the scene
starts with the whole viewport (design principle #4, *Dark, Cinematic
Aesthetic*). One click on the gear expands it, and the translucent fill keeps
it from fighting the scene while open. The gear is the button named
`⚙ Display controls` in `get_widgets`, and the close button of the open panel
`🗙 Collapse display controls`: each glyph, then the words of its hover text.

```
┌────────────────────────────────────────────────────────────┐
│ 12,043 pts | 17 imgs | 60 fps   Pos: [1.2, -3.4, 0.8]   ⚙ │  collapsed
│                                                            │
│                                                            │
│  ⟂                          Point3D #841 | depth: 2.13     │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ 12,043 pts | 17 imgs | 60 fps   Pos: [1.2, -3.4, 0.8]   ✕ │  expanded
│                                      ┌───────────────────┐ │
│                                      │ ▾ Layers          │ │
│                                      │   ☑ Points        │ │
│                                      │   ☑ Camera Images │ │
│                                      │   ☑ Grid          │ │
│                                      │   ☑ Points at ∞   │ │
│                                      │   ☐ Target indic… │ │
│                                      │ ▾ Size            │ │
│                                      │   Points  ──●──   │ │
│                                      │   ∞ (px)  ─●───   │ │
│                                      │   Scene   ──●──   │ │
│                                      │ ▸ Patches         │ │
│                                      │ ▾ Camera          │ │
│                                      │   ☑ Maintain Z-up │ │
│                                      │   FOV 45°  ─●──   │ │
│                                      │   [Reset FOV]     │ │
│                                      │ ▸ Advanced        │ │
│                                      │ ▸ Debug           │ │
│                                      └───────────────────┘ │
│  ⟂                          Point3D #841 | depth: 2.13     │
└────────────────────────────────────────────────────────────┘
```

**Anchor**: top-right, inset from the viewport edge. The existing overlays
occupy all four corners plus the top centre
([user-experience.md](user-experience.md#information-overlays)), and
top-right is the cheapest to vacate — it holds only the touchpad diagnostics,
which move into the HUD's Debug section (they are developer instrumentation and
should not be permanently burned into the viewport anyway).

**Position is relative to the viewport rect, recomputed every frame.** The HUD
lives in a dock tab that the user can resize, re-dock, or tab away from. An
`Area` at a fixed screen position would detach from the panel; the fixed
position must be derived from the viewport rect on each frame. In practice the
HUD is built by `Viewer3D::show_hud`, called from `dock.rs` immediately before
`Viewer3D::show` and from the same `Ui`, and takes its viewport rect from
`ui.available_rect_before_wrap()` — which is exactly the rect `show` then hands
to `allocate_painter`. The split exists for borrows: the HUD needs `&mut
AppState` whole, while `show` borrows `reconstruction` and `selected_image` as
separate fields. The `Area` is anchored with an `Align2::RIGHT_TOP` pivot, so
the collapsed gear and the wider expanded panel share a right edge without
either needing to know its own width.

**Expanded width** is fixed (220 pt) so slider tracks do not jitter as
labels change. If the viewport is too small to show the expanded HUD without
covering more than about a third of it, the HUD does not open on its own and
stays collapsed to the gear. Concretely: the expanded panel opens on its own
only in a viewport of at least 472 × 300 pt (twice the panel's width-plus-insets,
and enough height for a few sections). At the minimum width the panel spans half
the viewport horizontally but only part of it vertically, so the area it covers
stays under a third. An open the size refused is remembered, not discarded —
widen the panel and the HUD expands without a click.

**A click on the gear opens the HUD at any size.** The size rule decides only
what the HUD does on its own as the panel is resized; a click
is a request to see the controls, so it is carried out even when the panel then
covers most of a narrow viewport. The panel stays open, whatever the viewport's
size, until its close button is clicked, which hands the decision back to the
size rule.

**Every section is visible at once — the panel never scrolls.** Its height is
whatever its content needs, and `constrain_to(viewport)` keeps it on screen. A
scroll container inside a floating panel this small costs more than it saves:
it hides controls behind a gesture that the viewport underneath also consumes.

**The panel is slightly translucent** (88% fill opacity), so a little of the
scene shows through and it reads as floating over the viewport rather than
bolted to it. Not lower: slider tracks and checkmarks have to stay legible
against a bright point cloud.

### The tool strip sits beside the HUD and is not part of it

The viewport's tool strip, two icon buttons at the left edge that choose
between Navigate and the eraser brush
([`edits/eraser-brush.md`](edits/eraser-brush.md)), is a second floating
control in the HUD's style: an `egui::Area` on the same layer, built by
`show_tool_strip` beside `show_hud` before the viewport claims its rect. It is
not a HUD section, because the HUD holds display settings and collapses to a
gear, while the current tool changes what a left drag does and has to stay
visible. Its rect, `tool_strip_rect`, is excluded from the same input paths
as `hud_rect` (below).

### The lock banner borrows the style and is not part of the panel

While a camera is being moved by hand ([`edits/move-camera.md`](edits/move-camera.md))
the viewport draws a three-line banner top-centre, under the camera-position and status
lines: what is in hand, the residual it costs, and the two keys that end it. It
is in the HUD's vocabulary, 12 pt text on a translucent dark ground, and it is
drawn by the viewport's own overlay painter rather than by `show_hud`, for two
reasons. It describes a gesture the viewport is in the middle of and disappears
with it, so it is not a control anyone can leave open or closed; and it must not
be reachable by the pointer at all, since every pixel of the viewport under it
is navigating the camera the banner is about. The HUD's rect is excluded from
every pointer path (below); the banner's deliberately is not.

### The proposal banner

While a camera model proposal is open on the node the viewport shows
([`edits/switch-camera-model.md`](edits/switch-camera-model.md)), the viewport
draws a banner in the same place and style, outside the HUD panel and not
reachable by the pointer, for the same reasons
([`viewer_3d/overlay.rs`](../../crates/sfm-explorer/src/viewer_3d/overlay.rs)
`draw_proposal_banner`, its words in
[`camera_model_proposal/banner.rs`](../../crates/sfm-explorer/src/camera_model_proposal/banner.rs)).
A proposal refuses Move Camera on its node, so the two banners are never shown
together.

- **The first line** names the proposal: the camera and the node, the source
  and target models and the target's coefficient count (`Proposal for camera 0
  of kerry_park: OPENCV_FISHEYE → SFMTOOL_FISHEYE, 8 coefficients`), or for a
  refit of a spline the count and domain end before and after, as the refit's
  version label names them (`Proposal for camera 0 of kerry_park: refit
  spline, 8 → 12 coefficients, domain 150.1° kept`). A refused fit reads `…,
  fit refused`.
- **While Preview retriangulation is ticked**, the next line reads
  `Triangulating…` while the proposal's job has no answer for the current
  generation, `No preview: ` and the refusal where the node cannot be
  retriangulated or the job's run refused, and once the answer is in, the
  preview's counts: the proposal's tracks, how many move, with the median and
  90th-percentile distance a finite point that moves travels, in the
  reconstruction's units, and how many are left where they were for too few
  usable rays (`3020 tracks: 2950 move, median 0.0123, p90 0.0450; 3 left
  where they were for too few usable rays`).
- **Where any point loses its position**, a line in the failure colour gives
  their count broken down by the proposed run's `PointVerdict`, largest first,
  worded as the Retriangulate edits' Action Log row words them (`37 lose their
  position: 37 behind a camera that sees them`).
- **Where the selected point is one of them**, a last line in the failure
  colour gives its reason in `PointVerdict::label`'s words (`Point 5121: behind
  a camera that sees it, so at infinity`).

Each line wraps at the narrower of the view less a 16 px margin and 640 px,
and the panel is as wide as its widest line, so at any width of the 3D view
the words stay inside it and no line runs into the next. The words are in the
12 pt proportional font, which draws the `→` of a model change from its last
face, Hack ([architecture.md](architecture.md) § "Fonts").

Both banners start at `BANNER_TOP`, 64 px below the view's top edge, under the
stats line, the status line (`STATUS_TOP`, 28 px) and the row the camera
position drops to in a narrow view (`POSITION_THIRD_ROW_TOP`, 46 px), so
neither covers the status message an edit or a tool call leaves there or the
camera position.

---

## Sections

Collapsible (`egui::collapsing_header::CollapsingState` under explicit,
`Ui`-independent ids — `hud::section_id`), with open/closed state remembered for
the session. Defaults: Layers, Size, and Camera open; Patches, Advanced, and
Debug closed.

| Section | Contents |
|---------|----------|
| **Layers** | Show Points, Show Camera Images, Show Grid, Show Points at Infinity, Target indicator ([viewport-navigation.md](viewport-navigation.md#the-target-indicator-checkbox)), Show all measurements ([measurement-view.md](measurement-view.md#drawing-measurements)) |
| **Size** | Point Size (log₂, −3…+3) + reset, Infinity Point Size (1–16 px), Length Scale (0.001–100, log) |
| **Patches** | Patch Opacity, Patch Size, Patch Edge Cutoff, Colour Correction ([patch-rendering.md](patch-rendering.md#colour-correction)); drawn while some node draws patches |
| **Camera** | Maintain Z-up ([viewport-navigation.md](viewport-navigation.md#maintain-z-up)), Field of View (10°–120°) + reset |
| **Advanced** | EDL Line Thickness (0.5–8 px), Frustum Size (0.05–5, log), Target Size (0.05–5, log), Target Fog (0.5–100, log) |
| **Debug** | Controls-help toggle, fps toggle, MCP status line toggle ([action-log.md](action-log.md#the-viewport-status-line)), touchpad diagnostic counters |

Every checkbox and slider but the field of view is one entry of
`viewer_3d::display::Field`
([display.rs](../../crates/sfm-explorer/src/viewer_3d/display.rs)): the field it
is stored in, its label, its slider's range and shown decimals, and the Action
Log text a change to it records (`Grid off`, `Point size 1.5`). The HUD builds
its widgets from that list, and the MCP tools `get_viewer_3d_display` and
`set_viewer_3d_display` read, check and write the same fields through it
([mcp-server.md](mcp-server.md#get_viewer_3d_display--set_viewer_3d_display)),
so a range or a text cannot differ between the two. A widget records its change
only when a person was on it (`ActionLog::is_action`), since a slider rounds
and clamps the value it is handed on every frame it is drawn and reports that as
a change; the entry itself is written by `Field::record`, the call the tool's
diff makes for each field it changed. The field of view is part of the view,
which `set_view` sets, and stays outside the list.

The **count readout** for points at infinity is not a HUD widget: it belongs
with the point/image counts already painted top-left, so the scene stats line
reads `N points (M at infinity) | K images | F fps`, dropping the parenthetical
when the reconstruction has no `w = 0` points and the fps when the Debug toggle
is off. Since [scene-graph.md](scene-graph.md) the counts are summed
over the *visible* nodes and the line leads with `R reconstructions | ` once
more than one is contributing. While the Track Table filters the 3D view,
`(S shown)` follows the point count
([point-cloud-rendering.md](point-cloud-rendering.md) § "UI — shipped").

The Layers toggles are **master switches** across every loaded node: effective
visibility of a layer is the AND of the toggle here, the node's master eye, and
the node's group eye, both of the latter living in the Scene panel. There is no
Patches toggle: dots and patches are two ways of drawing the same points, so
Show Points governs both, and each node's **point style** in the Scene panel
says which way its points are drawn
([scene-graph.md](scene-graph.md#point-style)). The Patches section appears
while *any* node draws patches, its style Patches and its patch data present
(`hud::draws_patches`). Its opacity reaching 0 draws the points that have a
patch as dots. The Grid stays global-only — it belongs to the world, not to a
reconstruction.

Three changes in behaviour from the menu:

- **Patch controls are hidden, not greyed.** In the menu the patch controls
  were wrapped in `add_enabled_ui(has_patches, …)` and showed as dead widgets
  for the common `sift_files` reconstruction. In the HUD the whole Patches
  section is omitted while no node draws patches. Whether a node can is shown
  where it is chosen, by the point style selector under its Points row, which a
  node with patch data carries.
- **The always-on overlays become togglable.** Controls help and the fps
  readout get toggles in Debug, satisfying the intent the UX spec previously
  claimed for the controls help. Both default to on, so the move changes
  nothing until the user asks it to.
- **Points at infinity get a visibility toggle.** Hiding them is a
  `show_infinity` flag in `PointUniforms` that makes the vertex shader emit a
  clipped vertex, not a filtered upload: `instance_index` has to stay equal to
  the global `recon.points` index or picking, hover and selection break.

---

## Input arbitration

This is the part that needs care. `Viewer3D::show` allocates the **entire**
available rect with `Sense::click_and_drag` and then runs orbit / pan / zoom /
click handling across it. A HUD floating inside that rect means every input
path needs a rule.

**The HUD rect is authoritative.** Build the HUD first, capture the union of
its rects (gear when collapsed, gear + panel when expanded) into a
`hud_rect: Option<Rect>` on `Viewer3D`, and have every input path below consult
it. Building first is safe: an `egui::Area` is a separate layer and still
paints above the scene texture regardless of call order, so the HUD is
constructed before input handling but drawn after it.

| Path | Rule |
|------|------|
| **Scroll / zoom** | `handle_scroll` is gated on `platform::pointer_in_rect(ctx, rect)`. That helper is a raw geometric containment test — on Windows it reads the OS cursor position directly and knows nothing about egui layers. So the gate is `pointer_in_rect(rect)` with `hud_rect` and the tool strip's `tool_strip_rect` excluded, each tested in the same logical coordinate space. |
| **Gestures** | Same gate, same fix — `handle_gestures` and `handle_pinch` take `pointer_over` from the same helper. |
| **Drag / orbit** | An `Area` on a higher layer claims the pointer, leaving `response.dragged()` false. **Verified against egui 0.34, re-verified on 0.36**: `hit_test` keeps only the top-most layer covering the search area, so the painter's `WidgetRect` never reaches `hits.click` / `hits.drag`, and `dragged()`, `clicked()` and `hovered()` are all false. No `hud_rect` fallback is needed; `hud/tests.rs` pins the behaviour so a future egui change surfaces as a test failure rather than a viewport that orbits while a slider is dragged. |
| **Click / pick** | Excluded by the same mechanism as drag. A click that starts on the HUD must never deselect the current entity. `hover_pixel` follows for free: `Response::hover_pos` returns `None` when the response is not hovered, so the HUD never feeds the depth/pick readback either. |
| **Fly keys** | `handle_fly_keys` reads `key_down(W/A/S/D/…)` unconditionally. Any text-entry widget in the HUD (a `DragValue`) would fly the camera while being typed into. Gate all keyboard handling — `handle_fly_keys` *and* `handle_keyboard`'s Z / `,` / `.` / Home shortcuts — on `!ctx.egui_wants_keyboard_input()` (`wants_keyboard_input` is the deprecated spelling, from egui 0.34 on). That reports focus only for widgets that actually consume text, so clicking a HUD checkbox does not disarm the fly keys. |

There is no such guard anywhere in `sfm-explorer` today — the viewport has
never had to share its rect with a widget. These are new rules, not
adjustments to existing ones.

---

## State ownership

| State | Home | Rationale |
|-------|------|-----------|
| The setting values themselves | `AppState` (unchanged) | The renderer already reads them there; moving them would be churn for no gain |
| `hud_open`, `hud_rect`, `tool_strip_rect` | `Viewer3D` | Per-viewport UI state, same place as `camera_view` and `hover_pixel` |
| `maintain_z_up` | `Viewer3D` | Navigation state, beside the camera it turns, as the field of view the same section edits is. Q and E in the viewport's own input turn it off |
| Per-section collapsed flags | egui's own `CollapsingState` memory, under the stable ids from `hud::section_id` | Already exactly session-scoped, with per-section defaults via `load_with_default_open`; duplicating it into `Viewer3D` fields would only add a sync step. The explicit ids keep it addressable from outside the HUD |

Nothing is persisted across runs; the HUD starts collapsed to its gear each
launch (`Viewer3D::hud_open` starts `false`).

---

## Why the View menu is gone rather than repurposed

The obvious move, once the controls had a home in the viewport, was to keep the
View menu and give it dock-panel visibility instead. That was tried and dropped:
the panels could not be closed at the time, so the menu existed only to justify
itself. Panel visibility came back later on its own terms and under its own name,
in the **Panels** menu — [panel-layout.md](panel-layout.md) — beside **File** and
**Go**. The Advanced section is also the first and only surface for
`edl_line_thickness`, `frustum_size_multiplier`, `target_size_multiplier` and
`target_fog_multiplier`, none of which the View menu ever exposed.

---

## Open questions

- **Does the HUD auto-hide during navigation?** Fading it out while a drag or
  fly key is active would keep the cinematic look, but flicker during the
  tune-adjust-look loop would be worse than a static panel. Leaning static.
- **Should Length Scale sit under Size or Advanced?** It is a scene-wide
  parameter that also drives frustum and target-indicator size, so it is
  arguably not a "size" control in the same sense as point size.
- **Docked variant?** If the HUD grows past ~8 sections, an
  `egui_dock`-native "Viewport Settings" tab would be a better home than a
  floating panel. Not worth it at the current control count.
- **Keyboard shortcuts for the visibility toggles?** Deliberately out of scope
  here — this spec covers pointer operation only. Direct bindings for the
  frequently-flipped toggles are a plausible follow-up once the HUD has been
  used enough to show which ones those actually are.

---

## Alternative considered: a toolbar row

A plain toolbar row above the viewport, exactly like
`dock.rs::show_overlay_toolbar`. It is consistent with the existing panel
precedent and sidesteps **every** rule in
[Input arbitration](#input-arbitration), because it is laid out beside the
painter rather than over it.

Rejected because it consumes vertical viewport space permanently, does not
scale to ~18 controls in one row, and breaks the full-bleed viewport that the
UX spec treats as a design principle. Worth revisiting if the input
arbitration proves harder than expected — it is the natural fallback.
