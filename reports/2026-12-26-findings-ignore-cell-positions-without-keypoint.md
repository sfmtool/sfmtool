# Findings: ignore-cell-positions-without-keypoint

Findings made while making a translation ignore a masked-plane fit's cell
positions where the observation that names the place has no keypoint, on
branch `ignore-cell-positions-without-keypoint`, outside that change.

## Spec

**A drag through an observation with a cluster position and no keypoint does not land that sighting under the pointer**

- **Location:** [`crates/sfmtool-core/src/bench/steps.rs`](../crates/sfmtool-core/src/bench/steps.rs),
  `pointed_at`, `translate_patch_to_pixel` and `follow_centre`.
- **Problem:** Confirmed by running on a track stated by hand; not confirmed
  on a track that steps made. `pointed_at` reads the dragged observation's place from
  `Observation::site`, which is its track keypoint or, where it has none, its
  cluster slot's position. `translate_patch_to_pixel` then corrects the move
  so that the slid point of that place lands on the pixel. `follow_centre`
  reads only the track keypoint, so for an observation with a cluster
  position and no track keypoint it writes the projection of the moved
  centre, which is the pixel only where the cluster position was the centre's
  projection.
  [editable-track.md](../specs/core/bench/editable-track.md#placing-sizing-and-turning-by-hand)
  says that through `Viewpoint::Observation` "that sighting lands under the
  pointer". The audit of this branch ran it in a test that was not
  committed: on the fold track of `bench/tests/keypoints_from_cells.rs`, an
  `in` view of the fit was given no track keypoint and a cluster seed 3 px
  from where its keypoint was, and `translate_patch_to_pixel` through it
  left its keypoint 3.1 px from the pixel asked for, with
  `TranslateToPixelReport::pixel` saying where it landed. An `EditableTrack`
  is a value a caller can state, so the public step accepts such a track.
  Whether the bench's steps make one was not run: `add_observation` at the
  track stage gives an observation a cluster seed and a keypoint, and a
  translation that leaves it `NoProjection` removes the keypoint, keeps the
  cluster seed and turns it `out`, so it would need its verdict set `in`
  again. With cell positions given, such a dragged observation has no
  keypoint, so the positions are ignored.
- **Proposed fix:** Have `follow_centre` carry the place `site` gives, or
  have `pointed_at` refuse such an observation as `NoPlace`, and add a test
  of the drag.
- **Effort:** Small.
- **Risk:** Low.
