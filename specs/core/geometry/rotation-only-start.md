# Rotation-Only Start

A rotation-only start poses a set of images as if the camera had turned on
the spot without moving: one rotation per image, every camera centre at one
shared point, and every cluster of matched features a bearing, a direction at
infinity rather than a position. That model is exact for distant scenery,
such as a skyline or a far hillside, and for a camera turned on a tripod, and
it is the part of a capture that rotations between image pairs fix before
anything is known about where the cameras stand. It is built from three calls:
one finds rotations between image pairs, one turns pair rotations into a
rotation per image, and one fits the bearings to those rotations and says
which observations the model cannot explain. The observations it refuses are
the near scenery, whose parallax carries the baselines a later step reads.

Three callers use it. [Far-field rotation initialization](rotation-init.md)
runs the first two calls and then seeds a metric frame from the near field.
The seed prototype's rotation-only member is the same model over its own pair
rotations. And it is what the SfM Explorer needs to pose selected images with
rotations at one centre and every cluster a direction.

## Rust API

The calls live in
[rotation_only.rs](../../../crates/sfmtool-core/src/geometry/rotation_only.rs),
bound as `sfmtool.geometry.homography_rotation_edges`,
`sfmtool.geometry.average_rotations` and `sfmtool.geometry.fit_rotation_only`
by [rotation_only.rs](../../../crates/sfmtool-py/src/geometry/rotation_only.rs).

```rust
// sfmtool_core::geometry::rotation_only
pub struct RotationEdge {
    pub image_a: u32,
    pub image_b: u32,
    pub rotation: Matrix3<f64>, // R_b = rotation · R_a (world-to-camera)
}

pub struct EdgeCorrespondences {
    pub cluster_indexes: Vec<u32>, // the pair's shared clusters, ascending
    pub positions_a: Vec<[f64; 2]>,
    pub positions_b: Vec<[f64; 2]>,
    pub far_field: Vec<bool>,      // homography inliers
}

pub struct HomographyRotationEdgesOptions {
    pub seed: u64, // default 0
}

pub struct HomographyRotationEdges {
    pub edges: Vec<RotationEdge>,
    pub correspondences: Vec<EdgeCorrespondences>, // aligned with edges
}

pub fn homography_rotation_edges(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    width: u32,
    height: u32,
    f0: f64,
    options: &HomographyRotationEdgesOptions,
    progress: &Progress,
) -> Result<HomographyRotationEdges, RotationOnlyError>;

pub struct AveragedRotations {
    pub image_indexes: Vec<u32>,       // the largest component, ascending
    pub rotations: Vec<Matrix3<f64>>,  // world-to-camera, aligned
    pub root: Option<u32>,
    pub sweeps: usize,
}

pub fn average_rotations(
    edges: &[RotationEdge],
    weights: Option<&[f64]>, // one per edge, finite and positive
    progress: &Progress,
) -> Result<AveragedRotations, RotationOnlyError>;

pub struct RotationOnlyFit {
    pub bearings: Vec<[f64; 3]>,  // per cluster id, NaN where none
    pub residuals_px: Vec<f64>,   // per observation
    pub refused: Vec<bool>,       // per observation
}

pub fn fit_rotation_only(
    cameras: &[CameraIntrinsics],
    camera_indexes: &[u32],   // per image
    posed_images: &[u32],
    rotations: &[Matrix3<f64>],
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    max_error_px: f64,
    progress: &Progress,
) -> Result<RotationOnlyFit, RotationOnlyError>;
```

A rotation-only start of a pinhole capture at a shared focal is the three in
a row:

```rust
let found = homography_rotation_edges(
    &clusters, &images, &positions, width, height, f0,
    &HomographyRotationEdgesOptions::default(), &progress,
)?;
let averaged = average_rotations(&found.edges, None, &progress)?;
let fit = fit_rotation_only(
    &[camera], &vec![0; image_count],
    &averaged.image_indexes, &averaged.rotations,
    &clusters, &images, &positions, 2.0, &progress,
)?;
// fit.bearings: one direction per cluster; fit.refused: the near field.
```

### Why three calls

The three steps have different inputs, and each caller needs a different
subset of them, so each is a call of its own rather than one call with
switches.

- **The pair rotations depend on the lens.** The homography test reads pixels
  of a shared pinhole at one focal, which is what `rotation_init` has. A caller
  with another lens, such as a fisheye, or with its own estimates of the pair
  rotations, fits them on rays with
  [`fit_ray_rotation`](relative-pose.md) and starts at the averaging. So
  `average_rotations` takes plain `RotationEdge`s, which carry no
  correspondences, and `homography_rotation_edges` returns the
  correspondences beside the edges rather than inside them.
- **`rotation_init` needs the far/near partition and not the bearings.** It
  reads each edge's near field to seed a baseline, and the union of the far
  fields to start those clusters at infinity in its finishing adjustment. It
  never fits bearings, so the fit is a separate call.
- **The fit takes rotations from anywhere.** The rotations may come from the
  averaging, from a caller's own spanning tree, or from a solve whose
  rotations a caller wants to read as a rotation-only model. So it takes
  posed images and their rotations, not an `AveragedRotations`.

Rotations are matrices throughout, not quaternions, so the output of one call
is the input of the next bit for bit, and so the relative rotations of
`fit_ray_rotation`, which are matrices, pass to the averaging unchanged.
Every rotation is in the canonical camera frame (the camera looks along `−Z`,
`+Y` up). The bindings take and return `(n, 3, 3)` arrays.

`homography_rotation_edges` takes a `&Progress`: it runs a RANSAC per
candidate pair, and reports a count of the pairs tried in the unit `pair`.
`fit_rotation_only` takes one too: it makes two passes over the observations,
an unprojection each and then a projection each, about 0.28 µs per
observation, so a capture of four million observations takes over a second.
It reports a count of observations over both passes, in the unit
`observation` with a total of twice the observation count, and checks for
cancellation every 65,536 observations (`FIT_PROGRESS_CHUNK`).
`average_rotations` takes one as well: its work is linear in the edges for
each of at most 20 sweeps, and a chain of 100,000 images over 299,994 noisy
edges that does not settle runs all 20 in about 1.4 s. It reports the count
of sweeps run, in the unit `sweep` with the cap of 20 as its total, since it
stops below the cap once the rotations settle, and checks for cancellation
before it builds the tree and before each sweep. Measured through the
bindings on the test-data ground truths with their tracks read as clusters, the fit takes 6.5 ms on
dino_dog_toy's 85 images and 23,432 observations, the edge builder 0.2 s on
the same, and the averaging of 1,000 images over 2,994 noisy edges 3.7 ms
(5 sweeps).

### The seed prototype's rotation-only member

The seed prototype's `rotation_only_hypothesis`, in `scripts/exp_fast_seed.py`
on the seed work's branch, builds a rotation-only member from its own pair
rotations: `fit_ray_rotation` on the rays of its best-covisible pairs, which
works for a fisheye, with each pair's inlier count beside its rotation. On
these calls it is:

```python
edges = ray_rotation_edges(...)        # its own: (inliers, a, b, R_ab) per pair
avg = average_rotations(pairs, rotations, weights=inlier_counts,
                        progress=progress)
fit = fit_rotation_only([cam], np.zeros(n_img, np.uint32),
                        avg["image_indexes"], avg["rotations"],
                        obs_c, obs_i, obs_uv, 2.0, progress=progress)
dirs = fit["bearings"]                  # its per-cluster directions
keep = ~fit["refused"] & posed[obs_i]   # its membership mask
```

The weighted tree prefers the edges with the most inliers, as the
prototype's own maximum-consensus spanning tree does, and the averaging then
refines it. Its member differs from the prototype's in two ways. The
rotations are averaged over every edge rather than read off the tree alone,
and the tree is rooted at the image with the most summed weight rather than
the largest component's first image, which changes only the world frame. And
the direction rule differs: the prototype takes each cluster's direction
from the world ray of its reference observation, which fits it exactly, where
`fit_rotation_only` takes the mean viewing direction, so every observation's
residual is a measurement and a cluster seen twice is refused only once its
two rays are about twice the bound apart. The relaxation that reads the
member computes its angular bound from the focal itself, so it reads nothing
from the member that these calls do not give.

### Errors

Every call returns `RotationOnlyError` for input it cannot use, never a
panic: arrays of different lengths, decreasing `cluster_indexes` (the edge
builder's clusters are contiguous runs), a position that is not finite, a
focal or `max_error_px` that is not finite and positive, an image or camera
index out of range, a rotation that is not a rotation (an entry that is not
finite, or `RᵀR` off the identity or the determinant not positive, to within
`1e-6`), an edge joining an image to itself, edge weights that are not one finite
positive value per edge, a posed image listed twice, a
camera with a rolling shutter the projection cannot apply, and a cancelled
`Progress` given to any of the three. An image index the edge builder sizes a table by is refused at
`MAX_ROTATION_IMAGES` (2²⁷), and a cluster index the fit sizes its bearings
by at `MAX_ROTATION_ONLY_CLUSTERS` (2²⁷); a table that cannot be allocated is
`OutOfMemory`. `average_rotations` sizes its tables by the images its edges
name, not by the largest index, so it needs no such limit. The bindings raise
`ValueError`, and `InterruptedError` for a cancellation.

### Python

```python
homography_rotation_edges(cluster_indexes, image_indexes, positions_xy,
                          width, height, f0, *, seed=0, progress=None)
    -> {"image_pairs" (E, 2) uint32, "rotations" (E, 3, 3),
        "offsets" (E + 1,) int64, "cluster_indexes" (M,) uint32,
        "positions_a" (M, 2), "positions_b" (M, 2), "far_field" (M,) bool}

average_rotations(image_pairs, rotations, *, weights=None, progress=None)
    -> {"image_indexes" (N,) uint32, "rotations" (N, 3, 3),
        "root" int | None, "sweeps" int}

fit_rotation_only(cameras, camera_indexes, posed_images, rotations,
                  cluster_indexes, image_indexes, positions_xy, max_error_px,
                  *, progress=None)
    -> {"bearings" (C, 3), "residuals_px" (n_obs,), "refused" (n_obs,) bool}
```

An edge's correspondences are rows `offsets[e]:offsets[e + 1]` of the
correspondence arrays.

## Frame convention

The conjugate homography `H = K R K⁻¹` is a relation between *pixel*
coordinates, and the pixel frame is the optical one: `+X` right, `+Y`
**down**, looking along `+Z`. The rotation that comes out of `K⁻¹ H K` is
therefore expressed optically. The canonical frame differs from it by a flip
of the last two axes, so the conversion is a conjugation by

```
S = diag(1, −1, −1),      R_canonical = S · R_optical · S
```

which is its own inverse (`S² = I`). It is applied once, where an edge is
built: no edge leaves the builder in the optical frame. Getting it wrong
raises no error, because `S R S` is still a rotation matrix, of the same
angle. Since `S = −M` with `M = diag(−1, 1, 1)`, `S R S = M R M`: an
unconjugated rotation is the rotation of the scene mirrored left to right, so
rotations about the vertical `Y` axis and the viewing `Z` axis come out in
the wrong sense and rotations about `X` do not. The observations are not
mirrored, so the result is not a clean mirror image of the scene but
rotations that disagree with the observations. The edge test in
[tests.rs](../../../crates/sfmtool-core/src/geometry/rotation_only/tests.rs)
compares each edge with the true relative rotation, so it fails without the
conjugation. `rotation_init`'s own tests pan by about 2° per image, small
enough for its finishing adjustment to move unconjugated rotations back, so
they pass either way.

## Mechanism

### Rotation edges

One pass over the cluster runs builds the shared-cluster count and mean
feature displacement of every covisible image pair, as the focal vote's pair
tables do: each cluster keeps one position per member image (the last
observation wins) and contributes every pair of its distinct member images.
The builder makes these tables itself rather than reading the sampled
`ClusterCovisibility` tables, because a single sampled member pair per
cluster undercounts covisibility far enough to leave too few pairs with the
25 shared clusters the gate below requires, on exactly the parallax-poor
captures this method exists for.

Candidate pairs: each image proposes its 3 covisible partners of largest mean
displacement among those with at least 25 shared clusters and a mean
displacement of at least `0.05 × diagonal`. The cap is on what an image
proposes, not on its edges: an image also gains every pair a partner
proposes, so it can end with more than 3 edges, and a candidate that fails
validation is not replaced by the next partner. Each pair is tried once, in
a fixed order: by image, then by displacement descending, then by partner.
Per candidate: estimate the homography over the pair's shared-cluster
correspondences, in coordinates centred on the principal point, with
[`estimate_homography`](focal-vote.md#homography-estimation) at an inlier
gate of 3 px of symmetric transfer error; require at least 12 inliers;
validate it as a conjugate rotation at `f0` by the orthogonality residual
(`< 0.12`; a homography of a finite plane never passes). A validated edge
stores the polar-orthogonalized `K⁻¹ H K`, conjugated into the canonical
frame, and its inlier partition: H-inliers are the edge's far field,
H-outliers its near field.

### Averaging

Over the largest connected component of the edge graph (the most images,
the one holding the lowest image index among ties): spanning-tree
propagation from the image with the largest summed edge weight (the lowest
index among ties), whose rotation starts at the identity, then iterative
rotation averaging. Each image's rotation is re-estimated as the weighted
chordal mean of its neighbours' propagated estimates, `R_j ← polar(Σ over
edges (i,j) of w_ij · R_ij · R_i)`, sweeping the component in ascending image order and using each
update at once, until the largest single-image update in a sweep falls below
0.1° or after 20 sweeps (`MAX_AVERAGING_SWEEPS`). Averaging reduces the error
that accumulates along a chain of edge rotations, which tree propagation
alone passes on to the images at the end of the chain.

### Edge weights

A caller may give each edge a weight, finite and positive, saying how far the
edge is trusted: the inlier count of the fit that produced it is the natural
one. The weights enter both halves, because both halves otherwise treat a
barely supported edge like a strong one.

- **The tree** is a maximum-weight spanning tree, grown in Prim's order from
  the root: its frontier holds the edges from the images placed so far to
  those not yet placed, and it takes the heaviest next, and among equal
  weights the one that entered the frontier first, an image's edges entering
  in its sorted neighbour order when it is placed. The start the averaging
  refines then reaches every image through its best-supported path, so a
  light wrong edge does not set the start of everything beyond it. The root
  is the image with the largest summed edge weight, the one the most support
  meets.
- **The chordal mean** scales each edge's term by its weight. The mean of
  rotations under the chordal distance with weights is exactly that weighted
  sum projected onto the rotations, so a weight is a count of how many times
  the edge is counted, which is what an inlier count means.

Without weights every edge has the weight 1. The tie rule then makes the tree
the breadth-first tree over the sorted neighbour lists from the image with
the most edges, and multiplying a term by 1 changes no bit, so the result is
the unweighted averaging bit for bit; `rotation_init` passes no weights and
its output depends on that. Equal weights other than 1 give the same tree,
and rotations that differ only by rounding.

The averaging has no robust loss and drops no edge: a wrong edge, light or
not, still pulls its two images toward a wrong rotation, by its share of
their summed weight. A caller with edges it believes wrong leaves them out.

### The rotation-only fit

Under the model every camera is at one centre, so a cluster is a direction
and an observation's world-frame ray `Rᵢᵀ · ray(xᵢ)` is a sighting of it.
The bearing is the **mean viewing direction** of the cluster's observations
in the posed images: the normalised sum of those unit rays. It is the
direction closest to all of them in summed chord length, it depends on the
observations and not on their order, and no observation fits it by
construction, so every residual is a measurement.

Each observation in a posed image is reprojected from its cluster's bearing
through the image's rotation alone, since a translation does not move a
point at infinity. Its residual is the pixel distance to the observation,
and it is refused when that is not below `max_error_px`. A bearing with no
projection in the image is refused at an infinite residual: one behind a
perspective camera (`z ≥ 0` in the canonical frame), or one outside the lens
model's domain, as `CameraIntrinsics::ray_to_pixel` says. A fisheye images
past 90° off axis, so for a ray-path model the domain is the only test. A
cluster whose rays sum to zero has no bearing (`NaN`), and its observations
are refused. An observation in an image that is not posed takes no part: its
residual is `NaN` and it is not refused.

The bound is a pixel bound, not an angle, because a pixel is the unit the
observations are measured in for every lens model; an angle would have to be
carried through each lens's local scale. The caller states it: there is no
default, because how far a direction may miss before an observation counts
as near field is the caller's policy.

For a cluster seen twice, the bearing sits halfway between the two rays, so
both observations are refused once the rays are about `2 × max_error_px`
apart. A rule that took one observation's ray as the bearing would refuse
the other at `max_error_px` and never refuse the first.

## Implementation notes

`average_rotations` maps the images its edges name onto their ranks in
ascending order before it builds any table. The map keeps the images' order,
so the component, the root and the sweep order are those the averaging would
take over the images' own indexes, and the rotations are the same bit for
bit. `rotation_init` calls the same averaging over its own image count, and
calls the edge builder through a crate-private form that also hands back the
per-image cluster lists it built, which the translation growth reads.

## Testing

[tests.rs](../../../crates/sfmtool-core/src/geometry/rotation_only/tests.rs)
checks, on a synthetic capture of a near and a far cloud: that each edge's
rotation is within 0.3° of the true relative rotation and its far field is
the far cloud; that the edges are deterministic and the progress counts every
candidate; that a cancelled `Progress` stops each of the three calls, an uncancelled one
counts every observation of the fit's two passes, and the averaging counts
the sweeps it ran; that averaging the
edges gives every image's rotation to within 0.5°; that averaging clearly
beats tree propagation on a long noisy chain with skip edges; that the
largest component comes back in the caller's own sparse image indexes,
rooted at its highest-degree image, with exact relative rotations; that
without weights the tree is breadth-first; that with weights the tree reaches an image through heavy edges rather than a light
wrong one, and the weighted mean lessens that edge's pull, while equal
weights match none and bad weights are refused; that the
fit at the true rotations keeps the far cloud and refuses the near; that its
bearings do not depend on observation order; that a bearing behind a
perspective camera is refused while a fisheye 100° off axis sees it; and
that each refused input is an error.
[test_rotation_only_rust_bindings.py](../../../tests/rust_bindings/geometry/test_rotation_only_rust_bindings.py)
runs the three calls in a row through the bindings and checks their layouts
and errors.

## Non-goals

- Edges for lenses other than a pinhole at a shared focal. The builder reads
  pinhole pixels; a caller with another lens fits pair rotations on rays with
  `fit_ray_rotation` and passes them to `average_rotations`.
- Rejecting edges in the averaging, or a robust loss in it.
- Translations. A rotation-only start places every camera at one centre;
  [rotation-init.md](rotation-init.md) grows translations from the near
  field, and the [baseline-direction](baseline-direction.md) and
  [translation-averaging](translation-averaging.md) operations read them from
  refused rows.
