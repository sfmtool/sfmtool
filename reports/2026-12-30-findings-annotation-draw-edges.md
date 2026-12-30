# Findings from drawing an edge in Image Detail (2026-12-30)

What the change that lets a person draw a new edge in Image Detail
(`annotation-draw-edges`) found outside its scope.

## GUI

**Image Detail paints a mark's hover text over its own hover tooltip.**

- Location: `draw_tooltip`'s call in
  `crates/sfm-explorer/src/image_detail/overlay.rs` and
  `ImageDetail::draw_measurements` in
  `crates/sfm-explorer/src/image_detail/measurements.rs`.
- Problem: with the pointer on a mark, a line or a sign of a measurement or an
  edge, the panel paints that thing's hover text beside the pointer. The hover
  tooltip, with the point of the feature under the pointer or, with *Intrinsics*
  on, the pixel, ray and distortion there, is painted beside the pointer too,
  and neither looks for the other. Both have the same default side, so one
  covers part of the other and neither can be read whole. Seen in a running
  viewer on `seoul_bull_sculpture_ground_truth_v02.sfmr` with *Intrinsics* on
  and the pointer on the sign of a vertex in another image; the code is the same
  for a mark and a line, whose texts are older than that sign.
- Proposed fix: compose one label, as `draw_tooltip` composes the feature's text
  and the intrinsics readout, with the mark's text first, or paint no tooltip
  while a mark is hovered. A frame test asserts that the two do not overlap.
- Effort: small. Risk: low.
