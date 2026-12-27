# Findings: ignore-cell-positions-without-keypoint

Findings made while making a translation ignore a masked-plane fit's cell
positions where the observation that names the place has no keypoint, on
branch `ignore-cell-positions-without-keypoint`, outside that change.

## Spec

**A drag through an observation with a cluster position and no keypoint may not land that sighting under the pointer**

- **Location:** [`crates/sfmtool-core/src/bench/steps.rs`](../crates/sfmtool-core/src/bench/steps.rs),
  `pointed_at`, `translate_patch_to_pixel` and `follow_centre`.
- **Problem:** A suspicion from reading the code, not confirmed by running.
  `pointed_at` reads the dragged observation's place from
  `Observation::site`, which is its track keypoint or, where it has none, its
  cluster slot's position. `translate_patch_to_pixel` then corrects the move
  so that the slid point of that place lands on the pixel. `follow_centre`
  reads only the track keypoint, so for an observation with a cluster
  position and no track keypoint it writes the projection of the moved
  centre, which is the pixel only where the cluster position was the centre's
  projection.
  [editable-track.md](../specs/core/bench/editable-track.md#placing-sizing-and-turning-by-hand)
  says that through `Viewpoint::Observation` "that sighting lands under the
  pointer". Whether a track-stage track can hold such an observation was not
  checked. With cell positions given, such a dragged observation has no
  keypoint, so the positions are ignored.
- **Proposed fix:** Find out whether a track-stage observation can have a
  cluster position and no track keypoint. If it can, have `follow_centre`
  carry the place `site` gives, or have `pointed_at` refuse such an
  observation as `NoPlace`, and add a test of the drag.
- **Effort:** Small.
- **Risk:** Low.
