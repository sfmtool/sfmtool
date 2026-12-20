# GUI interaction audit — 2026-11-21

An inventory of every pointer gesture SfM Explorer defines (click,
double-click, right-click, hover, modifiers and marks, in every panel), each
read in its spec and in its code, at `main` `e6aac050`. The findings are the
places where the viewer does not follow the interaction rules, proposed in
`specs/drafts/gui-interaction-rules.md` and since filed as
[`specs/gui/interaction-rules.md`](../specs/gui/interaction-rules.md),
cited by rule number (G1 to G12), or where a spec and its code disagree. The
code was read, not driven: findings marked **read from the code** were not seen
in a running viewer and need a repro before a fix. Paths are under
`crates/sfm-explorer/src/` for code and `specs/gui/` for specs.

## Summary

| # | Rule | Area | Finding |
|---|---|---|---|
| 1 | G6 | Scene tree | The `hovered:` row under Points cannot be clicked |
| 2 | G6 | Track Table, 3D view | A hover does not clear the image hover it does not produce (read from the code) |
| 3 | — | Specs | `cross-panel-hover.md`'s table of hover sources is out of date |
| 4 | G1 | Image Detail | The click on a feature has no spec, and the spec calls the panel display-only |
| 5 | G2 | Track Table, Scene tree | A row that denotes a point has no double-click |
| 6 | G3, G8 | 3D view | A frustum has no right-click menu |
| 7 | G1 | 3D view | Alt+click selects as well as setting the target, which the spec does not say |
| 8 | G4 | 3D view | Zoom to fit has no Move Camera check (read from the code) |
| 9 | — | Move Camera | Selecting another node's image does not end a held camera |
| 10 | G10 | Track View | A double-click on a recent-items chip may focus two items (read from the code) |
| 11 | G1 | Camera Intrinsics | The image-name link re-selects the selected image |
| 12 | — | Image Browser | A click stops animation playback, which no spec says |
| 13 | G12 | Track View | Shift-click adds one row instead of selecting a range |
| 14 | G1 | Image Detail | A click on an empty part of the photograph keeps the selected point |
| 15 | G3 | Image Detail | A right-click on a feature does not select its point |
| 16 | G2, G9 | Scene tree | A double-click on a Bench row raises Track View through `show_panel`, not `show_panel_beside` |

## Findings

### 1. The Scene tree's `hovered:` row cannot be clicked

The Points group shows a `hovered:` row while a point is hovered, and the spec
says a click on it selects that point. With the pointer over the tree, the tree
sets `has_pointer` (`scene_graph/mod.rs:373`) and reports no point hover, so
the dock clears `hovered_point` (`dock.rs:1228`) and the row disappears as the
pointer reaches it. Either the row keeps the hover it shows while the pointer
is over it, or the row goes.

> _Status (2026-12-07): **Done** — the row is gone. Keeping it could not
> work under G6: the tree clears the point hover as the pointer enters the
> panel, before the pointer reaches the row, and keeping a hover the tree does
> not produce would break G6. The Points group now shows only the `selected:`
> row, `SceneGraphResponse` no longer carries a point hover (the dock clears
> it while the tree has the pointer), `scene-graph.md` says why there is no
> hover row, and `track-table.md` no longer says the Scene tree sets the point
> hover, branch `fix-1207-02-hovered-row-click`._

### 2. A hover does not clear the image hover it does not produce

G6: the panel under the pointer sets the hover it produces and clears the
other. The Track Table sets `hovered_point` and never clears `hovered_image`
(`track_table_panel.rs:1032-1034`). The panels that own no hover (Edit History,
Action Log, Background Tasks) clear neither, and the 3D view updates the hover
only while `hover_pixel` is set (`app.rs:1254`), so leaving it may leave a
frustum or thumbnail highlighted until the pointer leaves the window.
`cross-panel-hover.md` says leaving a panel clears both. Read from the code.

> _Status (2026-12-07): **Done** — every part held. Each panel that produces a hover now writes both fields through `AppState::own_hover` while it has the pointer (the Track Table now clears the image hover, and so does Track View's Edited mode, which also left it), the 3D view owns the hover through `AppState::keep_hover` while `hover_pixel` is set, and after the dock has drawn `AppState::forget_unowned_hover` (which replaces `forget_hover_without_pointer`) clears both when no panel owned the hover, which covers Edit History, Action Log, Background Tasks, the 3D view's HUD, the tab bars and the pointer off the window. Tests check the three panels with no hover, Track View's and the Track Table's ownership; `cross-panel-hover.md`, `track-table.md`, `mcp-server.md` and `interaction-rules.md` describe it, branch `fix-1207-03-hover-clearing`._

### 3. `cross-panel-hover.md`'s table of hover sources is out of date

It omits the Scene tree, Track View and the Track Table. `track-table.md:683`
says the Scene tree sets the point hover, which it does not (finding 1).

> _Status (2026-12-07): **Done** — the table now lists the Scene tree (an image row's image, no point), Track View (an observation row's image), the Track Table (a live row's point) and the Measurement View (an endpoint block's image), and names the panels that produce no hover, branch `fix-1207-03-hover-clearing`. The `track-table.md` sentence is corrected by PR #1489 (branch `fix-1207-02-hovered-row-click`), not here._

### 4. Image Detail's click on a feature has no spec

A click on a tracked feature selects its point (`image_detail/overlay.rs:536-546`,
`dock.rs:877-883`), which `cross-panel-hover.md` and `track-view.md:296` rely
on. `multi-panel-image-browser.md:88` calls the panel "display-only (no
selection input)" and line 156 lists "Selection input (3D Viewer only)", and no
section says what the click does.

> _Status (2026-12-07): **Done** — `multi-panel-image-browser.md` § "Selection
> input" no longer says "3D Viewer only" and says that a click on a feature
> that observes a point selects that point and a click off every feature
> clears it, and its "Image Detail → others" line no longer calls the panel
> display-only, branch `fix-1207b-06-empty-photo-click-clears-point` (made
> for finding 14)._

### 5. A row that denotes a point has no double-click

G2: a double-click on a point moves the 3D view onto it. A double-click on a
point in the 3D view, a feature in Image Detail and a Bench row all do; a Track
Table row (`track_table_panel.rs:1855-1920`) and the Scene tree's `selected:`
row (`scene_graph/mod.rs:1308-1320`) do nothing.

> _Status (2026-12-08): **Done** — confirmed: neither row read a
> double-click. Both now report one (`TrackTablePanel::take_point_open`,
> `SceneGraphPanel::take_point_open`), which `app.rs` applies after the dock
> through `app::apply_point_open`: the `Edit on Bench` point gesture a
> double-click on a feature in Image Detail makes (select, stage or focus,
> raise Track View beside the panel) and the G4 move onto the point that
> path makes, which moves nothing while a camera is held. A Ctrl double-click
> opens nothing. The Track Table row's hover text names the double-click.
> G2's point row in `interaction-rules.md`, `track-table.md`, `scene-graph.md`
> and `panel-layout.md` updated; tests in `app/tests.rs`,
> `track_table_panel/tests.rs` and `scene_graph/tests.rs`, branch
> `fix-1207b-08-point-row-double-click`._

### 6. A frustum has no right-click menu

G3 and G8: the image menu is one menu offered wherever an image is the target.
A right-click on a thumbnail or an image row opens it; a right-click on a
frustum in the 3D view does nothing (`viewer_3d/mod.rs:565-570`).

> _Status (2026-12-08): **Done** — a right-click on a frustum now opens the
> image menu through the same `image_menu::show`, decided from the pick at the
> click's pixel and latched as `MenuTarget::Image`, selecting nothing; the dock
> carries the entry out through `apply_image_menu_action`, and
> `viewport-navigation.md` § "The image menu on a frustum" describes it, branch
> `fix-1207b-09-frustum-right-click-menu`._

### 7. Alt+click in the 3D view also selects

Alt+click sets the orbit target from the depth under the pointer and also
selects what is there (`app.rs:1283-1336`). `viewport-navigation.md` mentions
only the target. Either the spec says it selects, or the click stops selecting.

> _Status (2026-12-19): **Done** — confirmed: an Alt+click on a point or a
> frustum set the target and selected it too, and an Alt double-click staged
> the point's track or entered camera view, while an Alt+click on empty space
> already cleared nothing. The click stops selecting: Alt+click is a navigation
> gesture, and a G1 click never moves the 3D view. The click handling moved
> into `apply_viewport_click`, whose Alt branch sets the target and returns.
> Test `an_alt_click_in_the_3d_view_selects_nothing`; specs
> `viewport-navigation.md`, `camera-views.md` and `architecture.md` updated,
> branch `fix-1219-02-alt-click-selects`._

### 8. Zoom to fit has no Move Camera check

G4: nothing moves the 3D view while a camera is held for Move Camera.
`Viewer3D::turn_and_move_target_to`, `move_target_to` and `turn_toward_bearing`
check the lock; `Viewer3D::zoom_to_fit_points` (`viewer_3d/mod.rs:1397-1418`)
does not, so a double-click on a reconstruction or camera row may move a held
camera. Read from the code.

> _Status (2026-12-07): **Done** — confirmed: a double-click on the held
> camera's own reconstruction row or on a camera row, the row menu's `Zoom to
> Fit`, and `Z` with no camera selected all framed through
> `zoom_to_fit_points` and carried the held camera off while leaving the lock
> set. `zoom_to_fit_points` now refuses while a camera is held and returns
> whether it framed; the Scene panel and `Z` say so in the status line. Test
> `zoom_to_fit_moves_nothing_while_a_camera_is_held`; specs
> `interaction-rules.md` G4, `edits/move-camera.md`, `camera-views.md`,
> `viewport-navigation.md` and `action-log.md` updated, branch
> `fix-1207-01-zoom-to-fit-lock`._

### 9. Selecting another node's image does not end a held camera

`edits/move-camera.md:77-78` says selecting another node ends the lock. A click
on a reconstruction row of another node does (`dock.rs:1194-1206`), and so does
any double-click that enters camera view; a single click on another node's
image row or frustum does not (the callers of `camera_lock::exit_implicitly`
are `app.rs:1301` and `dock.rs:642, 1202, 1425`).

> _Status (2026-12-07): **Done** — confirmed: a single click on another
> node's image row or frustum, and any other selection in another node but a
> reconstruction or Bench row (a camera or point row, a dot in the 3D view, an
> MCP selection tool), left the lock held. Every selection setter now records
> the node it names, and `camera_lock::exit_implicitly_on_selection` ends a
> lock on another node after the MCP drain and after the pick read-back, as a
> commit, which is what the reconstruction row already did (its own check is
> gone). The `Z` gap is closed too: `Z` with the held image selected eased the
> viewport back onto the stored pose and dropped the move with the lock still
> set, and `Z` with another image selected looked through it under the lock;
> the first is now refused with a status line, as `Home` and Zoom to Fit are,
> and the second commits first, as a double-click on another frustum does.
> Tests `selecting_in_another_node_commits_the_held_camera`,
> `a_selection_in_the_held_node_or_before_the_lock_keeps_it`,
> `z_on_another_image_commits_the_held_camera_first` and
> `z_on_the_held_camera_is_refused_and_keeps_the_move`; specs
> `edits/move-camera.md`, `camera-views.md`, `viewport-navigation.md`,
> `action-log.md` and `mcp-server.md` updated, branch
> `fix-1207b-01-held-camera-other-image`._

### 10. A double-click on a recent-items chip may focus two items

A click on a chip focuses its item, which leaves the strip, and the item just
left is put first, so the second click of a double-click can land on a
different chip (`track_view/recent.rs:124-146`). Read from the code.

> _Status (2026-12-08): **Done** — confirmed in a headless test: the chips are
> placed by egui's positional IDs, so the second click of a double-click on
> the first chip went to the chip drawn there after the focus, and refocused
> another item (on the first chip, the item just left). The strip now takes
> only the first click of a double- or triple-click, so a double-click focuses
> the one item it started on, as a click does under G10; `track-view.md` §
> "The recent items strip" says so, and
> `a_double_click_on_a_chip_focuses_only_its_item` tests it, branch
> `fix-1207b-10-recent-chip-double-click`._

### 11. The Camera Intrinsics image-name link does nothing

The link in the pose header selects the image that is already selected
(`intrinsics_detail/extrinsics.rs:141-144`, `intrinsics_detail/mod.rs:343-345`).

> _Status (2026-12-08): **Done** — confirmed: a plain click re-selected the
> selected image, which G1 says it should keep, and only a Ctrl-click did
> anything (it cleared the image). G1's table already lists the name as an
> image target, so G2 settles what it lacked: a double-click on it now enters
> camera view through the image, as a double-click on a thumbnail or a Scene
> tree image row does, through the same dock look-through
> (`IntrinsicsDetailResponse::request_camera_view`); a Ctrl double-click is
> two Ctrl-clicks. Test
> `a_double_click_on_the_extrinsics_image_name_asks_to_look_through_the_image`;
> `camera-intrinsics.md` § "5. Extrinsics" and "Response type" and G2's table
> in `interaction-rules.md` updated, branch
> `fix-1207b-11-intrinsics-image-link`._

### 12. An Image Browser click stops animation playback

`image_browser.rs` stops playback on a thumbnail click. No spec says so; G1
says a click selects and does nothing more. Either the spec states it as part
of selecting during playback, or the click leaves playback alone.

### 13. Shift-click on a Track View row is not a range

G12: Shift-click selects the range from the anchor, and Ctrl+Shift-click adds
it. Both Ctrl-click and Shift-click on a Track View row add or remove the one
row (`track_view/body/table.rs:1744`), as `bench.md:771-772` specifies.

> _Status (2026-12-12): **Done** — Track View's Edited-mode rows now take
> G12's four clicks, read by `click::RowClick`: a click and a Ctrl-click make
> the row the anchor, which `BenchRows` holds beside the selected
> observations, a Shift-click selects the rows from the anchor to the row in
> place of the selection and a Ctrl+Shift-click adds them, along the rows in
> the order the table draws them (`TrackBodyResponse::pick_row` carries that
> order). A mark in either bench layer still takes only its row's click and
> Ctrl-click, and the wire's `select_bench_observations` leaves no anchor.
> `bench.md` § "The selected observations" and `track-view.md` cite G12.
> Tests `a_row_reads_g12s_four_clicks`,
> `a_shift_click_selects_the_shown_rows_from_the_anchor` and
> `a_shift_click_on_a_row_carries_the_order_the_rows_are_shown_in`, branch
> `fix-1212-11-track-view-shift-range`._

### 14. A click on empty photograph keeps the selected point

G1: a click on empty space clears the selection a click there could have
made. In the 3D view it does. In Image Detail, a click on an untracked
keypoint or on empty photograph reports `select_point = None`, which the dock
ignores, so the selected point stays.

> _Status (2026-12-07): **Done** — confirmed in the code. A plain click in
> Image Detail that picks no tracked feature (empty photograph, a keypoint the
> solve matched to no point, the panel around the photograph) and that no bench
> handle or mark, measurement or Create Track Here's Control+Shift click takes
> now sets `ImageDetailResponse::clear_point`, and
> `ImageDetailResponse::apply_point_click`, which the dock calls, drops the
> selected point; a Ctrl-click there changes nothing. G1 in
> `interaction-rules.md` names those places, and `multi-panel-image-browser.md`
> § "Selection input" says what an Image Detail click does to the point (its
> "display-only" line now points there, which resolves finding 4). Tests
> `a_click_on_nothing_a_click_selects_clears_the_selected_point` and
> `a_click_on_a_bench_mark_off_the_handles_selects_its_row_and_clears_no_point`,
> branch `fix-1207b-06-empty-photo-click-clears-point`._

### 15. A right-click on a feature selects nothing

G3: a right-click on a point selects it before its menu opens. In the 3D view
it does (`viewer_3d/mod.rs:572-577`); on a feature in Image Detail it does not
(`multi-panel-image-browser.md:402`, "A right click selects nothing").

> _Status (2026-12-08): **Done** — G3 changed by maintainer decision so a
> right-click selects nothing anywhere: the 3D view no longer selects the point
> its menu opens on (`PointGesture::Opened` is gone), so the selection, the
> Action Log and a focused bench track are left alone. While a point's menu is
> open, the panel it was opened in draws that point with its hover highlight:
> the 3D view through `Viewer3D::menu_point` and `Viewer3D::hover_highlight`,
> Image Detail on the tracked feature under the menu's pixel through
> `ImageDetailResponse::menu_point`; the highlight goes when the menu closes.
> `interaction-rules.md`, `viewport-navigation.md`,
> `multi-panel-image-browser.md`, `track-view.md`, `measurement-view.md` and
> `edits/retriangulate-point.md` say so. Tests
> `a_right_click_on_a_point_selects_nothing_and_marks_the_point_while_its_menu_is_open`
> and
> `a_right_click_on_a_feature_selects_nothing_and_marks_its_point_while_the_menu_is_open`,
> branch `fix-1207b-07-right-click-selects-nothing`._
>
> _Status (2026-12-09): `measurement-view.md` § "Setting an endpoint by hand"
> and its Testing list, and `viewport-navigation.md` § "The point context
> menu", still said a right-click on a point selects it; they now say the
> point is selected only when an entry is chosen, branch
> `fix-1208-10-measurement-view-spec`._

### 16. A Bench row's double-click raises Track View over the panel it was made in

G2: a double-click raises a panel only through `show_panel_beside`; G9: a
gesture that raises a panel never covers the panel it was made in. A
double-click on a Bench row in the Scene tree is applied by `apply_bench_edit`
(`app.rs:1434-1445`), which calls `AppState::edit_bench_item_at`, and that
raises Track View with `show_panel` (`bench.rs:1880`). When Track View is
docked behind the Scene tree in the same node, the raise covers the tree.
`panel-layout.md` § "A raise from a gesture" (near line 174) presents this as
intended ("a double-click on a Bench row in the Scene tree ... raise through
`show_panel` itself"), so that paragraph changes with the fix. Found while
filing the rules, after this inventory; read from the code.

> _Status (2026-11-22): **Done** — `AppState::edit_bench_item_at` raises the item's panel (Track View for a track, Measurement View for a measurement) through `show_panel_beside(tab, Tab::SceneGraph)`, so it never covers the Scene tree; `panel-layout.md` § "A raise from a gesture" now lists the Bench-row double-click among the gestures that go through `show_panel_beside`, and a test checks that the tree stays in front, branch measurement-bench-item._

## Checked and found following the rules

- G1: clicks on thumbnails, image rows, camera rows, frustums, points, Bench
  rows, observation rows, histogram bins and bench marks select and move no
  view; none toggles off.
- G2: image targets enter camera view; reconstruction and camera rows frame
  their set; observation rows look through toward the feature; Bench rows and
  points move the view under G4; empty photograph in Image Detail zooms.
- G3: every menu opens through `context_menu::on_secondary_click`; tree rows
  and thumbnails select nothing.
- G4 and G5: `turn_and_move_target_to` and `Look::Reveal` as described.
- G7: bench handles and marks own their press in the 3D view and Image Detail.
- G9: every raise from a gesture goes through `show_panel_beside`, except the
  Bench row's double-click (finding 16).
- G11: an Edit History click jumps the cursor.
