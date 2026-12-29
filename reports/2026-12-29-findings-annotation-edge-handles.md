# Findings from adjusting an edge in Image Detail (2026-12-29)

What the change that made an edge item's marks and arrow tips handles
(`annotation-edge-handles`) found outside its scope.

## GUI

**An endpoint's mark follows the pointer after Escape abandons its drag.**

- Location: `ImageDetail::draw_measurements` in
  `crates/sfm-explorer/src/image_detail/measurements.rs`.
- Problem: while a measurement item's endpoint handle is dragged, the mark is
  drawn under the pointer when `press.moved` is set and the press is not a
  Ctrl-click's. `press.cancelled` is not read there. After Escape the release
  sets nothing, as specified, but until the button comes up the mark is still
  drawn under the pointer, so the photograph shows a move that will not be made.
  An edge item's handles, the bench track's handles and the 3D view's return to
  the undragged drawing on Escape.
- Proposed fix: add `!p.cancelled` to the filter, with a frame test that presses,
  moves, sends Escape and compares the mark's place.
- Effort: small. Risk: low.
