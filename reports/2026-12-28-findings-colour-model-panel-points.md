# Findings: colour-model-panel-points

Findings made while adding the points' view-direction terms to the Colour Model
panel and the Track Table, on branch `colour-model-panel-points`, outside that
change.

## GUI

**An edit moves a narrow Track Table's sideways scroll while it says *Updating…***
- Location: `crates/sfm-explorer/src/track_table_panel.rs` (`TrackTablePanel::show_node`, `show_header`).
- Problem: in a headless run of the panel 420 px wide, with its value columns scrolled to their right end, deleting a point moved the columns 10 px to the right on the second frame drawn from the version before, and they stayed there once the new table landed. At 350 px wide they moved 80 px, and at 668 px not at all. The largest scroll offset was that of a rows area 430 px wide in both cases, so the likely cause is that something the panel draws above the rows while they are out of date is 430 px wide and widens the panel's layout. That cause is not confirmed.
- Proposed fix: find what is drawn wider than the panel while the rows are out of date and let it wrap, or give the rows' scroll area the panel's visible width.
- Effort: small.
- Risk: low.
