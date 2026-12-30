# Findings from adjusting an edge in Image Detail (2026-12-29)

What the change that made an edge item's marks and arrow tips handles
(`annotation-edge-handles`) found outside its scope.

## GUI

**An endpoint's mark follows the pointer after Escape abandons its drag.**

> _Status (2026-12-29): **Done** — an abandoned press moves no mark as it is
> drawn, whether Escape or a frame without its photograph abandoned it, branch
> `annotation-edge-handles`._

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

**A drag of a bench track's handle edits the patch on a kept photograph.**

- Location: `ImageDetail::update_bench_drag` in
  `crates/sfm-explorer/src/image_detail/mod.rs`.
- Problem: while Image Detail keeps drawing the previous photograph as the
  selected one loads, rule G13 of
  [`specs/gui/interaction-rules.md`](../specs/gui/interaction-rules.md) says
  that it takes no drag, and
  [`specs/STANDARDS.md`](../specs/STANDARDS.md#a-viewer-gesture-follows-the-interaction-rules)
  holds every gesture to the rules. The panel gives itself a hover-only sense
  then, but this function takes its press from the raw pointer and
  `contains_pointer`, and does not read the sense. Confirmed in a headless frame
  test: with image 0 kept and image 1 selected and loading, a press on the
  outline of the focused track in image 0, a drag and a release return a
  `ResizeToPixel` edit for the dock to apply. A drag begun before the other
  image was selected is released the same way. Read in the code and not run: a held
  drag is also kept over frames that draw no photograph, in which this function is
  not called, and a release there is taken as one at the pointer when the
  photograph is drawn again.
- Proposed fix: take no press where the response senses no click, as
  `measurement_marks::follow` does, and abandon a held drag there and where a frame
  draws no photograph, with a frame test of each.
- Effort: small. Risk: low.
