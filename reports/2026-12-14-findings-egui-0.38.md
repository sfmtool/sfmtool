# Findings: egui-0.38

Findings found while making the change on the branch `egui-0.38` (the SfM
Explorer's egui stack moved from egui 0.36 and egui_dock 0.21 to egui 0.38
and egui_dock 0.23).

## GUI

**A left drag in any scroll area now stretches past its end and springs back**

- **Location:** every `egui::ScrollArea` of the viewer; the setting is
  `Spacing::scroll.kinetic.rubber_band`, which no code of
  [`crates/sfm-explorer`](../crates/sfm-explorer/src) sets except the Track
  Table's rows ([`track_table_panel.rs`](../crates/sfm-explorer/src/track_table_panel.rs)).
- **Problem:** egui 0.37 added rubber-banding to a scroll area: dragged or
  coasting past its end, the content follows with resistance and springs
  back, and an offset a panel sets past the end of the previous frame's
  content springs back the same way. egui turns it on for drag-to-scroll,
  which it allows only once it has seen a touch screen, and for a trackpad
  wheel. On Windows the viewer's left mouse button reaches egui as a touch
  contact (`platform::windows::create_manager` turns on
  `EnableMouseInPointer`; see [`context_menu.rs`](../crates/sfm-explorer/src/context_menu.rs)),
  so after the first left click every scroll area takes a left drag on its
  content as a drag-to-scroll and now rubber-bands it. The viewer's wheel and
  DirectManipulation pans are sent with `MouseWheelSource::Unknown`, which
  egui does not rubber-band. Not confirmed by running on a real window; read
  from egui's `scroll_area.rs` and `scroll_physics.rs`.
- **Proposed fix:** Decide whether the viewer keeps egui's rubber band. If
  not, set `rubber_band = false` once on the context's style at startup, and
  drop the Track Table's own setting.
- **Effort:** Small.
- **Risk:** Low; a panel that sets its own offset each frame (Track View's
  table) is the one to check.

**egui's roomier default spacing applies to every panel**

- **Location:** the egui context made in
  [`lib.rs`](../crates/sfm-explorer/src/lib.rs), which keeps egui's default
  style.
- **Problem:** egui 0.37 changed `Spacing`'s defaults: `button_padding` from
  4 × 1 to 8 × 2 points, `interact_size.y` from 18 to 20 and
  `item_spacing.y` from 3 to 4. Every button and row of the viewer is wider
  or taller, and lines of controls wrap sooner: in a Track View 600 points
  wide, the controls above the table now end about 300 points down and its
  first row starts at about 400, where a test pointer placed for 0.36 at 300
  points was over the second row. The branch keeps the panels whose
  specs promise a fit at the default window size (the Scene panel's point
  style line, the Background Tasks panel's lines) to the old spacing locally,
  and makes the Scene tree's rows 20 points high, but leaves the rest at
  egui's new default.
- **Proposed fix:** Decide whether the viewer keeps egui's new look. If not,
  set the 0.36 values on the context's style at startup and in the tests'
  contexts, and drop the local settings this branch added.
- **Effort:** Small to set; medium for the tests, which make about 300
  contexts of their own with `egui::Context::default()`.
- **Risk:** Low.
