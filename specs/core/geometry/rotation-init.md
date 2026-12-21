# Far-Field Rotation Initialization

## Purpose

Far-field rotation initialization poses a first handful of cameras on
captures whose parallax is too weak to seed any other way, by letting the
distant, parallax-free correspondences fix the rotations first and the near
ones supply the metric frame afterwards. It builds that initial
multi-camera reconstruction from cluster tracks by using the two point
populations for what each observes: parallax-free (far-field)
correspondences fix rotations between arbitrary image pairs through
conjugate homographies `H = K R K⁻¹`, independent of baseline;
parallax-bearing (near-field) correspondences then supply the metric
side — a seed baseline, structure, and translation growth — with
rotations held. The output is a posed core (rotations, translations,
triangulated points) for a caller's refinement machinery.

The first half, the rotations between image pairs and their average over
the capture, is the [rotation-only start](rotation-only-start.md), whose
calls a caller can also run on their own.

## Inputs

- The flat cluster-observation arrays, as in `focal_vote`: per observation a
  cluster id (`cluster_indexes`), an image id (`image_indexes`) and a
  full-pixel keypoint position (`positions_xy`), all of one length.
  `cluster_indexes` must be nondecreasing, so that each distinct cluster is
  one contiguous run, and each cluster and image index below 2²⁷. § "Errors"
  lists what the kernel refuses.
- The image size `width × height`, shared by every image. It sets the
  principal point, at the image centre, and the image diagonal that the
  displacement gate in § 1 scales by.
- A focal `f0` in pixels, shared by every image, typically a focal-vote
  consensus.
- `RotationInitOptions`: a `seed` for the homography RANSAC, the core's
  size bounds `min_images` and `max_images`, and the finishing adjustment's
  settings (§ 4).

The kernel models every image as one distortion-free pinhole camera, a
`SimplePinhole` at `f0` with its principal point at the image centre, and
reads the positions as pixels of that camera. It applies no distortion model
anywhere: the homography test of § 1, the seed rays and the resection all
assume that camera. Positions from a lens with real distortion, such as a
fisheye, give wrong poses and raise no error, so a caller with such a camera
undistorts the positions to a pinhole first.

## Frame convention

Every rotation this kernel takes in or hands back is in the **canonical camera
frame**: the camera looks along `−Z`, with `+Y` up, which is the frame the
`.sfmr` format stores and the rest of the codebase works in. The returned
`quaternions_wxyz` and `translations` are world-to-camera in that frame. The
edge rotations come out of a pixel-frame homography and are conjugated into
the canonical frame where each edge is built, as
[rotation-only-start.md](rotation-only-start.md#frame-convention) describes.

## Mechanism

### 1. Rotation edge graph

The kernel builds the rotation edges from three of the rotation-only start's
pieces ([rotation-only-start.md](rotation-only-start.md#the-pair-table)): the
pair table of `covisible_image_pairs`; its candidates by
`rotation_edge_candidates_by_displacement` at its defaults, per image its 3
covisible partners of largest mean displacement among those with at least 25
shared clusters and a mean displacement of at least `0.05 × diagonal`; and
the homography edges of `homography_rotation_edges` over those candidates at
its `seed`, each validated as a conjugate rotation at `f0`. A validated edge
stores `R_ij` and its inlier partition: H-inliers are the edge's far field,
H-outliers its near field. The rule is fixed here; a caller that wants
another rule, or edges from rays through another lens, composes the pieces
itself.

### 2. Global rotations

`average_rotations` ([rotation-only-start.md](rotation-only-start.md#averaging))
over the edges gives the rotations of the largest connected component of the
edge graph, by spanning-tree propagation from the highest-degree image and
chordal rotation averaging until the largest update falls below 0.1° or 20
sweeps. Below `min_images` (default 8) images in that component the call
poses nothing.

### 3. Seed baseline and structure

The component edge with the most near-field correspondences seeds the
metric frame: with `R` known on both ends, the epipolar constraint is
linear in the translation direction (`x₂ · (t × R_rel x₁) = 0`, solved
by SVD over the near rows); the sign is fixed by triangulation
cheirality (majority in-front wins, minimum 10). The seed pair's
near-field clusters triangulate into the initial structure; the second
camera's translation defines unit scale.

### 4. Translation growth

Grow over the component by rotation-locked resection: any unposed image
observing at least 12 triangulated points is a candidate, and its
translation resects under an 8 px trim gate needing at least 10
survivors. After each growth round, retriangulate all clusters over the
posed set and repeat until no image is added or the core reaches its size
budget (`max_images`, default 14). Finish with the adjustment in passes
([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)) over
the posed set at fixed `f0`, at `RotationInitOptions::passes`, the passes'
defaults with the consensus start unless the caller changes them. On the
synthetic far-field scenes without mismatches the passes end within 0.001°
of the schedule's median rotation error on every scene but one whose core is
the seed pair, where they end at 0.038° against the schedule's 0.048°. Where
10% of the keypoints are moved to random pixels and the core is only the
seed pair, they end within 0.012° of the pair's relative rotation, where the schedule the adjustment ran before
turned one such pair by 5.7°; on the ten-image cores with mismatches the
consensus start keeps every rotation within 0.04°, where the passes without
it turned one core's images by up to 13°
([bundle-adjustment-measurements.md § The rotation initialisation on the passes](bundle-adjustment-measurements.md#the-rotation-initialisation-on-the-passes),
§ [The consensus start's bound from the lower quartile](bundle-adjustment-measurements.md#the-consensus-starts-bound-from-the-lower-quartile)).
`RotationInitOptions::schedule`, `None` by default, runs the staged kernel
under the schedule it gives instead, as the finishing adjustment ran before
the passes; it remains until the schedule's types are removed
([../../drafts/bundle-adjustment-inclusion.md](../../drafts/bundle-adjustment-inclusion.md)
step 4).

That adjustment starts the far field at infinity, over a mask the kernel
builds itself as the deduplicated union of the H-inlier clusters of the
component's validated edges. The mask is not optional and not the
caller's to supply: with the far clusters started as finite points, a
dominant far cloud rewards baseline collapse, and LM reduces the scale
toward a zero baseline, where the core degenerates to a panorama. Each solve
is individually well behaved, and the reductions add up across the
solves. Started as
directions, the far clusters sit at zero inverse depth, where they carry no
translation column. Each starts at the mean of its observed rays turned
into the world by the posed rotations: the midpoint the growth triangulated
for rays this close to parallel lies near the cameras or behind them, and
read as a direction from the world origin it can miss every observation.
The schedule's re-triangulation rounds replaced such a row; the passes do
not re-triangulate a point in the solve, and from the midpoints they left
every image of 4 of 12 clean far-field cores classed stuck, with half the
points set aside, and turned the contaminated seed pairs by 5° to 43° from
a σ of 60 to 210 px at the start. A cluster the
growth left unplaced, seen in fewer than two posed images, and one no posed
image sees take no part in the passes. Under a schedule the far clusters
start from the midpoints, as before. The adjustment runs with the default crossing
([bundle-adjustment.md](bundle-adjustment.md) § "Free points: inverse depth
and the storage decision"), so at its end every point, far-field or not, is
stored as a position or a direction by what its rays support at the noise the
adjustment measures. Because the scale gauge is flat, the scale can also
change without affecting the cost, so after the adjustment the posed
translations and the positions are rescaled to pin the seed baseline back to
unit; the directions are left alone.

## Output

Posed-image indices with rotations (WXYZ) and translations, the
triangulated points (`NaN` where absent), `point_at_infinity` saying which
rows are unit world-frame directions as the finishing adjustment stored them,
and each posed image's inlier fraction: the share of its observations that
the passes kept, of a point they kept, with a residual within their inlier
test (`passes.classes.inlier_sigmas`, 5, times the noise level σ the
adjusted state measures), or under a schedule the share with a residual
below its last trim. A point the passes leave set aside as inconsistent with
its observations comes back unplaced (`NaN`). The far-field mask the
adjustment starts from is internal.

Input the kernel accepts can still give no core. It then poses nothing and
says why, as a `RotationInitNotPosed` reason:

| Reason | Name | When |
|--------|------|------|
| `NoRotationEdge` | `no_rotation_edge` | no rotation edge validates |
| `ComponentTooSmall { images, min_images }` | `component_too_small` | the largest connected component of the edge graph has fewer than `min_images` images, or fewer than 2 |
| `SeedTooFewNearRows { rows }` | `seed_too_few_near_rows` | the seed edge has fewer than 10 near-field correspondences |
| `SeedNoDirection` | `seed_no_direction` | the seed edge's near rows give no usable translation direction |
| `SeedTooFewInFront { in_front }` | `seed_too_few_in_front` | fewer than 10 of the seed's near-field correspondences triangulate in front of both cameras under either sign of the translation |

Each reason's `Display` is a sentence with its numbers, such as "the largest
connected component of the rotation edges has 5 images, fewer than 8", and
`name()` gives the snake-case name the binding returns.

## Errors

`RotationInitError` is what the kernel refuses. It checks, before computing
anything:

- `NoObservations`: `cluster_indexes` is empty;
- `Length { array, len, expected }`: `image_indexes` or `positions_xy` is not
  as long as `cluster_indexes`;
- `Focal { value }`: `f0` is not finite and positive;
- `MaxImages { value }`: `max_images` is below 2;
- `ClusterIndexTooLarge { cluster }`: a cluster index is at or above
  `MAX_ROTATION_ONLY_CLUSTERS` (2²⁷), the cap the rotation-only start puts on
  its own per-cluster table. The kernel sizes its point table, 24 bytes a
  row, by the largest cluster index, so the cap keeps that table at most three
  GiB, and it allocates the table with `try_reserve_exact`, refusing with
  `OutOfMemory { what, count }` when the allocation fails;
- `Schedule(reason)`: `options.schedule` is one the staged kernel refuses,
  empty or with a round whose trim or loss scale is out of range;
- `Passes(AdjustmentPassesError)`: a setting of `options.passes` is out of
  its range, as `AdjustmentPassesOptions::check` finds it.

The edge builder of § 1 then refuses the observations with a
`RotationOnlyError`, which the kernel returns inside
`Observations(RotationOnlyError)`: `cluster_indexes` decreases, a position is
not finite, an image index is at or above `MAX_ROTATION_IMAGES` (2²⁷), or its
per-image tables cannot be allocated. `Cancelled` is the caller's cancel,
whichever stage it stopped. Each error's `Display` names the input, such as
"positions_xy[3] is not finite"; the binding raises `ValueError` with it, and
`InterruptedError` for `Cancelled`.

## Progress

The kernel takes a `&Progress` and splits its range among its five stages,
each a phase at the depth of the `Progress` it was given:

| Phase | Share | Reports | Checks for a cancel |
|-------|-------|---------|---------------------|
| `Rotation edges` | 0.15 | a count of observations passed over by the pair table, unit `observation`, over the first 5% of the stage, then a count of candidate pairs tried, unit `pair`, over the rest | every 65,536 observations, and before each pair |
| `Rotation averaging` | 0.01 | a count of sweeps, unit `sweep`, of at most 20 | before each sweep |
| `Seed baseline` | 0.01 | nothing | no |
| `Translation growth` | 0.01 | a count of posed images, unit `image`, from 2 to `min(max_images, component size)`, and a note of the images posed | before each resection |
| `Finishing adjustment` | 0.82 | the passes' phases: the consensus start, then a phase per pass with its solve's rounds and iterations (under a schedule, a phase per round and its iterations) | before each pass, between rounds and iterations, and inside each damping-ladder rung |

The shares are the stages' parts of a run on a synthetic far-field capture
of 24 images, as § "Cost" gives them; within the rotation edges the pair
table took 2.5 ms and the homographies of its 60 candidates 52 ms, so the
table has 5% of that stage. A cancel during the finishing adjustment stops the
adjustment, which hands back the state it reached; the kernel then returns
`Cancelled` rather than that state.

## Cost

A run is the homography RANSAC of § 1, one per candidate pair (at most 3 per
image), and the finishing adjustment over the posed core's observations; the
averaging, the seed and the growth together take under 1% of it. The core is
at most `max_images` images, so the adjustment does not grow with the
capture, while the pair tables and the RANSAC of § 1 grow with the images and
observations. In a release build, a synthetic far-field capture of 10 images
(about 275 clusters, 2,650 observations) takes about 0.1 s, 97% of it in the
adjustment, and one of 24 images (about 590 clusters, 12,150 observations)
about 0.35 s, about 15% in the rotation edges and 85% in the adjustment. A
capture of hundreds of images spends a larger share in the rotation edges
than these shares give it.

## Interface

`rotation_init` lives in
[rotation_init.rs](../../../crates/sfmtool-core/src/geometry/rotation_init.rs),
bound as `sfmtool.geometry.rotation_init` by
[rotation_init.rs](../../../crates/sfmtool-py/src/geometry/rotation_init.rs).
It builds on the rotation-only start's `covisible_image_pairs`,
`rotation_edge_candidates_by_displacement`, `homography_rotation_edges` and
`average_rotations` ([rotation-only-start.md](rotation-only-start.md)),
rotation-locked resection
([rotation-locked-resection.md](rotation-locked-resection.md)), and the
adjustment in passes, or the staged kernel under an explicit schedule
([bundle-adjustment.md](bundle-adjustment.md)).

```rust
// sfmtool_core::geometry::rotation_init
pub struct RotationInitOptions {
    pub seed: u64,                         // default 0
    pub min_images: usize,                 // DEFAULT_MIN_IMAGES = 8
    pub max_images: usize,                 // DEFAULT_MAX_IMAGES = 14
    pub schedule: Option<Vec<BaSchedule>>, // None: the passes
    pub passes: AdjustmentPassesOptions,   // the passes' defaults
}

pub enum RotationInitOutcome {
    Posed(RotationInit),
    NotPosed(RotationInitNotPosed),
}

pub fn rotation_init(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    width: u32,
    height: u32,
    f0: f64,
    options: &RotationInitOptions,
    progress: &Progress<'_>,
) -> Result<RotationInitOutcome, RotationInitError>
```

The observations, image size and focal describe the capture and have no
default, so they stay arguments. `RotationInitOptions` holds the caller's
choices of how the call runs, and its `Default` holds the values above. The
`schedule` and `passes` fields follow the other callers of the adjustment
during the move to the passes (`BundleAdjustOptions`,
`PointSubsetAdjustmentOptions`): `None` runs the passes and `Some` the
kernel. The binding keeps `seed`, `min_images` and `max_images` as keyword
arguments with the same defaults, and runs the finishing adjustment at its
default, the passes.

The result keeps apart the two ways a call gives no core. Input that does
not fit, such as arrays of different lengths, is the caller's mistake and is
a `RotationInitError`, as it is for the rotation-only start's calls and for
`grow_reconstruction`. A capture whose data gives no start, such as one with
no far field, is a result the kernel reports in the `Ok`:
`RotationInitOutcome::NotPosed` with the reason, as `measure_essential_split`
reports a pair it cannot measure. A caller that tries many captures, or a
viewer step that runs the kernel, gets an answer for each and can tell the
person why no core was posed; `RotationInitOutcome::posed()` gives the core
as an `Option` for a caller that only wants to know whether there is one.

```rust
let progress = Progress::none();
match rotation_init(&clusters, &images, &positions, width, height, f0,
                    &RotationInitOptions::default(), &progress)? {
    RotationInitOutcome::Posed(core) => use_core(core),
    RotationInitOutcome::NotPosed(reason) => println!("no core: {reason}"),
}
```

```python
rotation_init(cluster_indexes, image_indexes, positions_xy,
              width, height, f0, *, seed=0,
              min_images=8, max_images=14, progress=None)
    -> {"outcome": "posed", "image_indexes", "quaternions_wxyz",
        "translations", "points", "point_at_infinity", "inlier_fractions"}
     | {"outcome": <reason name>, "reason": <sentence>}
```

The binding returns a dict in both cases, so a Python caller reads
`res["outcome"]` and, when it is not `"posed"`, prints `res["reason"]`. It
raises `ValueError` for a `RotationInitError` and for `positions_xy` not of
shape `(n, 2)`, and `InterruptedError` when `progress` was cancelled; it runs
the kernel under `progress` through `progress::run`, with the GIL released.

## Testing requirements

- Synthetic far-field-rich scene (near cloud + distant cloud, known
  poses): rotations recovered to sub-degree. The edges and the averaging
  have their own tests ([rotation-only-start.md](rotation-only-start.md#testing)).
- Seed and growth: recovered translations and structure match ground
  truth up to similarity on synthetic data; growth stops at
  `max_images`; a component below `min_images` is `ComponentTooSmall`.
- A capture with no valid rotation edges (all-parallax scene, every
  homography rejected by the orthogonality floor) is `NoRotationEdge`; a
  capture from one centre is `SeedTooFewNearRows`, and the same capture with
  random pixels added as near rows is `SeedTooFewInFront`.
- The rows `point_at_infinity` marks are unit rows, and at least 80% of them
  are far-cloud clusters.
- Each `RotationInitError` the checks give, with its message, in Rust and
  through the binding; a cluster index just below the cap is accepted.
- The five phases in order, the pair count ending at its total and the image
  count running from 2 to `max_images`; a cancelled `Progress` and a cancel
  at the start of the growth and of the adjustment give `Cancelled`, and
  `InterruptedError` through the binding.
- Determinism under a fixed seed; binding parity.
- The default finishing adjustment opens the passes' phases and an explicit
  schedule the kernel's rounds; a core of only the seed pair with 10% of the
  keypoints moved to random pixels ends within 0.05° of the pair's relative
  rotation, with more than 0.3 of each image's observations inliers and
  every point it places within 3 px of its observations, the points the
  passes set aside left unplaced; and a
  core of 12 of 24 images whose far-field midpoints miss their observations
  ends within 0.01° and with every image's inlier fraction above 0.95.

## Non-goals

- Focal estimation (`focal_vote` owns it; `f0` is an input).
- Growing beyond the core budget or verifying against appearance —
  widening and photometric verification belong to the caller.
- Loop-closure detection beyond what rotation averaging over the edge
  graph already provides.
