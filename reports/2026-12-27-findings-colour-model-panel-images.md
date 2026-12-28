# Findings: colour-model-panel-images

Findings made on the branch `colour-model-panel-images`, which adds the images
of a reconstruction to the Colour Model panel, outside that change.

## GUI

In the image menu, the reconstruction row's menu, the camera rows' menus and
the Colour Model row's menu, a click on a greyed entry leaves the menu up, so
its reason can be read. The menus below close on it. They are built from
`context_menu::on_secondary_click` or `context_menu::once_decided` without
`.close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)`, and egui's
default closes a menu on any click inside it. No interaction rule in
`specs/gui/interaction-rules.md` states which is right. G8 asks one behaviour
of one menu shown in two places, which bears on the third finding only.

**A click on a greyed entry closes Image Detail's context menu**

- **Location:** the `on_secondary_click(interact_response)` menu in
  `crates/sfm-explorer/src/image_detail/overlay.rs`.
- **Problem:** *Create Track Here*, *Edit on Bench* and the other entries are
  greyed, with the reason as hover text, where they cannot run. A click on one
  does nothing and closes the menu. Confirmed on the branch by a temporary
  headless test, not committed: with nothing on the bench, a right-click opened
  the menu, a click on the greyed *Add observation to bench track here* followed,
  and the entry was no longer painted. The menu on `main` is the same.
- **Proposed fix:** set the close behaviour above, as
  `crates/sfm-explorer/src/colour_model_panel.rs` does. Check that every entry
  that acts calls `ui.close()`, and add a test that clicks a greyed entry and
  then a live one.
- **Effort:** small.
- **Risk:** low: an entry that acts without calling `ui.close()` would leave
  the menu up.

**A click on a greyed *Switch Image…* closes the measurement endpoint's menu**

- **Location:** `switch_menu` in `crates/sfm-explorer/src/measurement_view.rs`.
- **Problem:** the menu's one entry is greyed where the endpoint is not placed,
  has no position, or the bench cannot be edited. A click on it then closes the
  menu. Confirmed on the branch by a temporary headless test, not committed: on
  an endpoint whose pixel no square holds, a right-click opened the menu, and
  after a click on the greyed entry the menu was not drawn. The menu on `main`
  is the same.
- **Proposed fix:** set the close behaviour above, with the same test. The one
  entry already calls `ui.close()` when it acts.
- **Effort:** small.
- **Risk:** low.

**The other menus with entries that can be greyed close on a click on one too**

- **Location:** the measurement rows in
  `crates/sfm-explorer/src/scene_graph/measurements.rs`; `index_files_row` in
  `crates/sfm-explorer/src/scene_graph/mod.rs`; `show_point_menu` in
  `crates/sfm-explorer/src/track_table_panel.rs`; the observation row's menu and
  the *Keep* switch's menu in `crates/sfm-explorer/src/track_view/body/table.rs`;
  `show_patch_entries` and `show_point_entries` in
  `crates/sfm-explorer/src/viewer_3d/mod.rs`.
- **Problem:** each lays out entries with `add_enabled` and a hover reason, and
  sets no close behaviour. Found by reading the code, not confirmed by running;
  they use the same two functions as the two menus above. The build entries of
  the Index Files rows are also in the reconstruction row's menu, where a click
  on a greyed one leaves the menu up, so the same entries behave in two ways
  ([G8](../specs/gui/interaction-rules.md),
  [STANDARDS.md](../specs/STANDARDS.md#a-viewer-gesture-follows-the-interaction-rules)).
- **Proposed fix:** make `CloseOnClickOutside` what `on_secondary_click_where`
  and `once_decided` in `crates/sfm-explorer/src/context_menu.rs` set, and drop
  the callers' own settings, which fixes the two findings above as well. Say in
  `interaction-rules.md` that a click on a greyed entry leaves its menu up.
  First check that every entry that acts, in every menu, calls `ui.close()`.
- **Effort:** small to medium, with a test per menu.
- **Risk:** low: as in the first finding, for every context menu.
