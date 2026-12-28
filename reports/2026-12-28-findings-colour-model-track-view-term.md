# Findings: colour-model-track-view-term

Findings made while correcting what Track View shows of a point's
view-direction term, on branch `colour-model-track-view-term`, outside that
change.

## GUI

**In a narrow Track View panel the geometry search boxes and the right end of the table are outside the panel**
- Location: `crates/sfm-explorer/src/track_view/body/mod.rs` (`geometry_search_boxes`, called by `show_edited` and `show_viewed`); `crates/sfm-explorer/src/track_view/body/table.rs` (`TrackBody::show_table`).
- Problem: each geometry search box is on one line with its label, beside the patch, and neither wraps nor is cut. In headless frames of the panel, in both modes, the second box ends at x = 477.6 points whatever the panel's width: 65.6 points past the inside of the right edge of a panel 420 points wide, and 308.6 points past it at 177. The box itself, at x = 437.6 to 477.6, is then wholly outside both panels, and at 177 points so is the first, at 370.3 to 410.3. The same row widens the layout the table is drawn in, whose headings and rows area also run from 8 to 477.6 points in both panels, so the right end of the table's view is outside the panel by the same amount, and scrolling the table to its right end does not bring that end into the panel. `specs/gui/track-view.md` § "The observation table" says the controls above the table, the geometry search boxes among them, fit the panel's width. `geometry_search_boxes` and `show_table` are the same at `eae5782f4`, before the branch.
- Proposed fix: let each box's label wrap, or move the boxes under the patch, where the panel has no room beside it, and give the table the panel's visible width whatever is drawn above it. Test in a headless frame of a narrow panel that both boxes, and the table's headings and rows area, end inside the panel.
- Effort: small.
- Risk: low.
