# Findings: resect-new-images

Findings made while registering two photographs added with Add Images to a
user reconstruction of 34 posed images (`qa-streetlamp-12s-v06`: 36 images in
all, 16320 × 12240 px, one `SFMTOOL_PINHOLE` camera with a radial B-spline,
embedded patches, current SIFT index and cluster-patches file), on branch
`findings-resect-new-images`. Neither finding was fixed there.

The two images were `20261122_155004.jpg` and `20261122_155155.jpg`. Resect
Image refused both: the first with "inlier fraction 0.13 below the 0.30 gate",
the second with "the best pose hypothesis has 3 inliers (8 needed)". The
reconstruction's median point RMS error is 0.48 px (90th percentile 1.45 px),
so the 3 px inlier bound and the 1.5 px cluster residual bound are not too
tight for its 200-megapixel images. Raising `max_cluster_residual_px` to 3, 6,
12 or infinity gave the same pose with more wrong pairs, and never gave the
second image more than 3 inliers.

## Geometry

**The resection's acceptance gate counts cluster pairs, so a pose its tracks support is refused when the clusters are mostly wrong**
- Location: `crates/sfmtool-core/src/geometry/resect_images.rs` (`finite_estimate`, the
  test of the inlier fraction against `ResectOptions::accept_gate`);
  `specs/gui/edits/resect-image.md` § "Mechanism", step 3, "The estimate is
  accepted when its inliers over all pairs are at least `accept_gate` of
  them".
- Problem: the gate divides the inliers by every pair, tracks and clusters
  together. Sampling already lets the tracks lead when there are at least
  three of them, but the gate does not, so many wrong cluster pairs pull a
  well-supported pose below 0.30. Measured on `20261122_155004.jpg` once it
  had a pose and 36 track observations (the reconstruction later saved as
  `qa-streetlamp-12s-v07`), through `sfmtool.geometry.resect_images`:
  - with the cluster-patches file, 106 pairs (36 tracks, 70 clusters), 17
    inliers (13 tracks, 4 clusters), fraction 0.16: refused at the default
    gate;
  - with the tracks alone, 36 pairs, 15 inliers, fraction 0.42: accepted,
    moving the pose 0.12° and 0.0014 scene-scale units. After
    re-triangulation the image's 36 observations reprojected with a median
    error of 1.48 px.

  The two estimates are the same pose, and the viewer's action always passes
  `TracksAndClusters`, so a person at the window cannot accept it. Before the
  image had any tracks, the cluster-only estimate was stable across seeds and
  residual thresholds (centre within 0.02 scene units, viewing direction
  unchanged at two decimals, 8 to 15 inliers of 70 to 273 pairs), and every
  setting was refused only by the gate.
- Proposed fix: when a target has at least `min_obs` finite track pairs, apply
  the gate to the track pairs alone, and use the clusters only to choose
  between and refine the poses the tracks allow, as the sampling already
  does. Another option is a tracks-only source for the viewer's action. Either
  would need the spec's Kerry Park and seoul_bull acceptance measurements
  repeated, because a gate on fewer pairs accepts on less evidence.
- Effort: small to medium (the code is small; the re-measurement is most of
  it).
- Risk: medium; a gate over the tracks alone could accept a target whose few
  tracks are wrong. A floor on the number of track inliers would bound that.

> _Status (2026-12-14): **Not done** — `specs/drafts/hand-driven-reconstruction.md` § "Resect Image's options" plans the second option, the viewer's *Resect Image* offering the `Tracks` source and `accept_gate`, and leaves the gate's rule as it is; branch `draft-sfmr-clusters`._

## GUI

**A newly added image whose clusters are mostly wrong has no way to get a first pose in the viewer**
- Location: `specs/gui/edits/move-camera.md` (Move Camera is greyed "when the
  image carries no pose"; `move_camera_image` refuses with "image N carries
  no pose to move"); `specs/gui/edits/resect-image.md` § "An unposed target";
  `specs/gui/edits/add-image-to-tracks.md` (needs a posed image).
- Problem: an image added with Add Images gets its first pose only from Resect
  Image, and with no tracks that estimate rests on clusters alone. When it is
  refused, the viewer offers no other way in. Move Camera refuses an unposed
  image, and Add Image to Tracks, which would give the image the tracks that
  make the resection reliable, needs a pose. For `20261122_155004.jpg` the way
  out was offline: take the refused estimate through `resect_images` with
  `accept_gate=0`, save it into a new `.sfmr`, and reopen it. Add Image to
  Tracks then joined 36 tracks at that pose (10 candidates below the ZNCC bar,
  3 too far), and a tracks-only resection confirmed it, as in the finding
  above.
- Proposed fix: let a person give an unposed image a starting pose in the
  viewer. Options are a "Register anyway" choice on a resection that the gate
  refuses but that has at least the 8-inlier consensus floor, or a Move Camera
  that starts an unposed image at a pose the person places, such as the
  current 3D view or a neighbour's pose. Either one feeds Add Image to Tracks,
  whose image matching is a second, independent check of the pose.
- Effort: medium.
- Risk: low to medium; an accepted wrong pose adds wrong observations. Add
  Image to Tracks's ZNCC bar and positional bound limit that, and undo
  reverses it.

> _Status (2026-12-14): **Not done** — `specs/drafts/hand-driven-reconstruction.md` § "A starting pose" plans a *Set Starting Pose* step (the 3D view's camera or a named posed image's pose), and § "Resect Image's options" a settable `accept_gate` in place of a "Register anyway" choice; branch `draft-sfmr-clusters`._

**An image that shares no reconstructed structure cannot be registered, and the refusal does not say so**
- Location: `crates/sfmtool-core/src/geometry/resect_images.rs` (the cluster
  pairs, and the refusal text); `specs/gui/edits/resect-image.md` §
  "Correspondence sources".
- Problem: `20261122_155155.jpg` is linked to the posed `20261122_155149.jpg`
  by 721 clusters with one kept member in each, 504 of them inliers to one
  essential matrix (a 65° rotation, median two-view parallax 16°). Those
  clusters are on the stair balustrade's top, where the reconstruction has
  no points and only 4 of them have members in a third posed image. So the
  resection's rule that a cluster needs at least two non-target posed images
  leaves the image with 35 to 215 pairs that agree on nothing. The refusal,
  "the best pose hypothesis has 3 inliers (8 needed)", reads as bad matches,
  when the image is in fact well matched to one posed neighbour and to no
  structure.
- Proposed fix: when an unposed target is refused, have the report also name
  the posed image it shares the most kept clusters with, and how many of
  those clusters reach no other posed image, so the person knows to build
  structure there first (Create Track Here or Find Nearby Tracks on that
  neighbour). Registering from a two-view relative pose would need a scale
  that such an image cannot supply, so that is not proposed.
- Effort: small.
- Risk: low; it changes only the report.

> _Status (2026-12-14): **Not done** — `specs/drafts/hand-driven-reconstruction.md` § "Cluster support" plans a read-only count beside the next-best-view count that names the posed image an unposed one shares the most clusters with, and § 5 "Hybrid tracks on the bench" the tracks that build structure there; the refusal text is unchanged; branch `draft-sfmr-clusters`._
