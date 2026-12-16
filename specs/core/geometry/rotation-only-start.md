# Rotation-Only Start

A rotation-only start poses a set of images as if the camera had turned on
the spot without moving: one rotation per image, every camera centre at one
shared point, and every cluster of matched features a bearing, a direction at
infinity rather than a position. That model is exact for distant scenery,
such as a skyline or a far hillside, and for a camera turned on a tripod, and
it is the part of a capture that rotations between image pairs fix before
anything is known about where the cameras stand. It is built from separate
calls, each usable on its own: one tabulates which image pairs see the same
clusters, two rules pick from that table the pairs to try, two builders find
the rotation of each pair tried (one from pinhole homographies, one from rays
through any lens), one turns pair rotations into a rotation per image, and
one fits the bearings to those rotations and says which observations the
model cannot explain. The observations it refuses are the near scenery, whose
parallax carries the baselines a later step reads.

Three callers use it. [Far-field rotation initialization](rotation-init.md)
runs the pair table, its own rule, the homography edges and the averaging,
and then seeds a metric frame from the near field. The seed prototype's
rotation-only member is the pair table, the prototype's rule, the ray edges,
the averaging and the fit (§ "The seed prototype's rotation-only member").
And it is what the SfM Explorer needs to pose selected images with rotations
at one centre and every cluster a direction, and to show the candidate pairs
before any fit.

## Rust API

The calls live in
[rotation_only.rs](../../../crates/sfmtool-core/src/geometry/rotation_only.rs),
with the pair table and its rules in
[rotation_only/pairs.rs](../../../crates/sfmtool-core/src/geometry/rotation_only/pairs.rs)
and the ray edges in
[rotation_only/ray_edges.rs](../../../crates/sfmtool-core/src/geometry/rotation_only/ray_edges.rs).
They are bound under the same names in `sfmtool.geometry` by
[rotation_only.rs](../../../crates/sfmtool-py/src/geometry/rotation_only.rs).

```rust
// sfmtool_core::geometry::rotation_only

// ── Which pairs to try ──
pub struct CovisibleImagePair {
    pub image_a: u32,
    pub image_b: u32,
    pub shared_clusters: u32,
    pub mean_displacement_px: f64,
}

pub fn covisible_image_pairs(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    progress: &Progress,
) -> Result<Vec<CovisibleImagePair>, RotationOnlyError>;

pub struct RotationEdgeCandidates {
    pub pairs: Vec<CovisibleImagePair>, // in the order to try them
    pub min_shared_clusters: u32,       // the floors the rule applied
    pub min_mean_displacement_px: f64,
}
impl RotationEdgeCandidates {
    pub fn image_pairs(&self) -> Vec<[u32; 2]>;
}

pub struct RotationEdgeCandidatesByDisplacementOptions {
    pub min_shared_clusters: u32,       // 25
    pub min_displacement_fraction: f64, // 0.05 of the image diagonal
    pub partners_per_image: usize,      // 3
}

pub fn rotation_edge_candidates_by_displacement(
    pairs: &[CovisibleImagePair],
    image_diagonal_px: f64,
    options: &RotationEdgeCandidatesByDisplacementOptions,
) -> Result<RotationEdgeCandidates, RotationOnlyError>;

pub struct RotationEdgeCandidatesBySharedClustersOptions {
    pub min_pairs: usize,                 // 120
    pub pairs_per_image: usize,           // 4
    pub min_shared_clusters_floor: u32,   // 8
    pub min_shared_clusters_ceiling: u32, // 30
}

pub fn rotation_edge_candidates_by_shared_clusters(
    pairs: &[CovisibleImagePair],
    image_count: usize,
    options: &RotationEdgeCandidatesBySharedClustersOptions,
) -> Result<RotationEdgeCandidates, RotationOnlyError>;

// ── The rotation of each pair ──
pub struct RotationEdge {
    pub image_a: u32,
    pub image_b: u32,
    pub rotation: Matrix3<f64>, // R_b = rotation · R_a (world-to-camera)
}

pub struct EdgeCorrespondences {
    pub cluster_indexes: Vec<u32>, // the pair's shared clusters, ascending
    pub positions_a: Vec<[f64; 2]>,
    pub positions_b: Vec<[f64; 2]>,
    pub far_field: Vec<bool>,      // what the edge's rotation explains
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
    image_pairs: &[[u32; 2]],
    width: u32,
    height: u32,
    f0: f64,
    options: &HomographyRotationEdgesOptions,
    progress: &Progress,
) -> Result<HomographyRotationEdges, RotationOnlyError>;

pub struct RayRotationEdgesOptions {
    pub max_error_px: f64,          // 3.0; the bound is max_error_px / f
    pub max_correspondences: usize, // 600
    pub min_inliers: usize,         // 20
    pub samples: usize,             // 256
    pub seed: u64,                  // 0
}

pub struct RayRotationEdges {
    pub edges: Vec<RotationEdge>,
    pub inlier_counts: Vec<usize>,                 // aligned with edges
    pub correspondences: Vec<EdgeCorrespondences>, // aligned with edges
}

pub fn ray_rotation_edges(
    cameras: &[CameraIntrinsics],
    camera_indexes: &[u32], // per image
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    image_pairs: &[[u32; 2]],
    options: &RayRotationEdgesOptions,
    progress: &Progress,
) -> Result<RayRotationEdges, RotationOnlyError>;

// ── A rotation per image, and the fit ──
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

A rotation-only start of a pinhole capture at a shared focal, with
`rotation_init`'s rule:

```rust
let covisible = covisible_image_pairs(&clusters, &images, &positions, &progress)?;
let candidates = rotation_edge_candidates_by_displacement(
    &covisible, (width as f64).hypot(height as f64), &Default::default(),
)?;
let found = homography_rotation_edges(
    &clusters, &images, &positions, &candidates.image_pairs(),
    width, height, f0, &HomographyRotationEdgesOptions::default(), &progress,
)?;
let averaged = average_rotations(&found.edges, None, &progress)?;
let fit = fit_rotation_only(
    &[camera], &vec![0; image_count],
    &averaged.image_indexes, &averaged.rotations,
    &clusters, &images, &positions, 2.0, &progress,
)?;
// fit.bearings: one direction per cluster; fit.refused: the near field.
```

and of any lens, such as a fisheye, with the prototype's rule and the inlier
counts as weights:

```rust
let candidates = rotation_edge_candidates_by_shared_clusters(
    &covisible, image_count, &Default::default(),
)?;
let found = ray_rotation_edges(
    &cameras, &camera_indexes, &clusters, &images, &positions,
    &candidates.image_pairs(), &RayRotationEdgesOptions::default(), &progress,
)?;
let weights: Vec<f64> = found.inlier_counts.iter().map(|&n| n as f64).collect();
let averaged = average_rotations(&found.edges, Some(&weights), &progress)?;
```

### Why separate calls

The steps have different inputs, and each caller needs a different subset of
them, so each is a call of its own rather than one call with switches.

- **Which pairs to try is a choice, not a step of a fit.** The edge builders
  take the pairs as input, and the rules that pick them are calls of their
  own, so a caller can try another rule, compare two rules on the same fit,
  pass pairs a person picked, or show the candidates and the numbers they
  were picked by before any fit runs. The rules read only the pair table,
  which `covisible_image_pairs` computes once from the observations: both
  rules, and a caller's own, rank the same shared-cluster counts and mean
  displacements.
- **The rules are two functions, not one with a rule option.** They share no
  setting: one ranks each image's partners by displacement against floors
  fixed in pixels of the image diagonal, the other ranks all pairs by shared
  clusters against a floor it reads off the data and a budget per image. One
  options struct covering both would have fields that mean nothing to the
  other rule, and an enum of the two would be two functions behind a match.
  Both return the same `RotationEdgeCandidates`.
- **The pair rotations depend on the lens.** The homography test reads pixels
  of a shared pinhole at one focal, which is what `rotation_init` has.
  `ray_rotation_edges` reads each image's pixels as rays through its own
  camera, for any camera model, fisheye included. A caller with its own
  estimates of the pair rotations starts at the averaging. So
  `average_rotations` takes plain `RotationEdge`s, which carry no
  correspondences, and both builders return the correspondences beside the
  edges rather than inside them.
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

### Progress and cost

Every call that can run over a second on a large capture takes a `&Progress`;
the two rules sort the pair table and take none.

- `covisible_image_pairs` makes one pass over the observations, but a cluster
  seen in `m` images adds to `m(m−1)/2` pairs, so its work grows with the
  square of the track lengths. Through the binding, a synthetic capture of
  500 images takes 0.39 s for a million observations in tracks of 20, 3.0 s
  for four million in tracks of 20, and 2.5 s for a million in tracks of 50. It reports a
  count of the observations passed over, in the unit `observation`, and checks
  for cancellation every 65,536 observations (`PAIR_TABLE_PROGRESS_CHUNK`), at
  the cluster boundary past each multiple.
- `homography_rotation_edges` runs a RANSAC per pair, and reports a count of
  the pairs tried in the unit `pair`.
- `ray_rotation_edges` runs a RANSAC per pair as well: on dino_dog_toy's
  ground truth (85 images, 23,432 observations) the prototype's rule picks 340
  pairs, and their ray edges (82 of them) take 0.15 s, 0.43 ms a pair; 400
  pairs of 800 correspondences each, the fit reading 600, take 0.59 ms a pair.
  So a few thousand pairs, the budget of four per image on a capture of 500
  images or more, take over a second. It
  reports a count of the pairs tried in the unit `pair` and checks for
  cancellation before each.
- `fit_rotation_only` makes two passes over the observations, an
  unprojection each and then a projection each, about 0.28 µs per
  observation, so a capture of four million observations takes over a second.
  It reports a count of observations over both passes, in the unit
  `observation` with a total of twice the observation count, and checks for
  cancellation every 65,536 observations (`FIT_PROGRESS_CHUNK`).
- `average_rotations`' work is linear in the edges for each of at most 20
  sweeps, and a chain of 100,000 images over 299,994 noisy edges that does
  not settle runs all 20 in about 1.4 s. It reports the count of sweeps run,
  in the unit `sweep` with the cap of 20 as its total, since it stops below
  the cap once the rotations settle, and checks for cancellation before it
  builds the tree and before each sweep.

Measured through the bindings on the test-data ground truths with their tracks
read as clusters, the fit takes 6.5 ms on dino_dog_toy's 85 images and 23,432
observations, the homography edges of `rotation_init`'s candidates 0.2 s on
the same, and the averaging of 1,000 images over 2,994 noisy edges 3.7 ms
(5 sweeps). The pair table takes 6.9 ms on the same capture.

### The seed prototype's rotation-only member

The seed prototype's `rotation_only_hypothesis`, in `scripts/exp_fast_seed.py`
on the seed work's branch, builds a rotation-only member from its own pair
rotations: `ray_rotation_floors` and `ray_rotation_edges` pick its
best-covisible pairs and fit `fit_ray_rotation` on their rays, which works
for a fisheye, with each pair's inlier count beside its rotation; a
maximum-consensus spanning tree chains them into a rotation per image; and
each cluster's direction is read off the posed rays. On these calls it is:

```python
cov = covisible_image_pairs(obs_c, obs_i, obs_uv, progress=progress)
cand = rotation_edge_candidates_by_shared_clusters(**cov, image_count=n_img)
floor = cand["min_shared_clusters"]
found = ray_rotation_edges([cam], np.zeros(n_img, np.uint32),
                           obs_c, obs_i, obs_uv, cand["image_pairs"],
                           min_inliers=max(6, min(20, floor // 2)),
                           progress=progress)
avg = average_rotations(found["image_pairs"], found["rotations"],
                        weights=found["inlier_counts"].astype(float),
                        progress=progress)
fit = fit_rotation_only([cam], np.zeros(n_img, np.uint32),
                        avg["image_indexes"], avg["rotations"],
                        obs_c, obs_i, obs_uv, 2.0, progress=progress)
dirs = fit["bearings"]                  # its per-cluster directions
keep = ~fit["refused"] & ~np.isnan(fit["residuals_px"])
                                        # its membership mask: posed, not refused
```

with `obs_c` nondecreasing, `cam` the prototype's camera at its focal
`f_rot`, and `n_img` its image table's length (a group layer passes its
group's image count). The rule's defaults are the prototype's capture-scope
settings: a budget of `max(120, 4 n)` pairs and a shared-cluster floor read
off the budget's rank and clamped to `[8, 30]`. The ray edges' defaults are
its constants: an angular bound of 3 px over the focal, at most 600
correspondences a pair by an even stride, 256 samples, seed 0, and the
inlier floor of `max(6, min(20, floor / 2))` that `ray_rotation_floors`
derives, passed in. On the nine tracked test-data `.sfmr` files, with their
tracks read as clusters and their first camera for every image, the
candidate pairs, the floor, and every edge's images, rotation and inlier
count match the prototype's `ray_rotation_edges` bit for bit, at both its
capture-scope settings and its fixed ones (120 pairs, floors 30 and 20).

What remains different is downstream of the edges, and in two corners of
the input:

- **The rotations per image.** The prototype chains a maximum-consensus
  spanning tree by Kruskal's order (edges by inlier count descending, ties in
  edge order), rooted at the lowest image of its largest component, and
  takes the tree's rotations as they are. `average_rotations` with the
  inlier counts as weights grows a maximum-weight spanning tree in Prim's
  order from the image with the largest summed weight, and then averages
  over every edge. Both trees are maximum-weight; they differ only where
  weights tie, and the root changes only the world frame. The averaging moves
  every rotation off the tree's toward the edges it did not use.
- **The directions.** The prototype takes each cluster's direction from the
  world ray of its reference observation, which fits that observation
  exactly; `fit_rotation_only` takes the mean viewing direction, so every
  observation's residual is a measurement and a cluster seen twice is refused
  only once its two rays are about twice the bound apart. The relaxation
  that reads the member computes its angular bound from the focal itself, so
  it reads nothing from the member that these calls do not give.
- **The cheirality test.** For a pinhole camera the prototype refuses a
  direction behind the camera by the sign along the principal point's ray;
  `fit_rotation_only` refuses `z ≥ 0` in the canonical frame, the same test
  for a camera whose principal point is its image centre.
- **Fewer than two candidate pairs.** The prototype's edge builder gives up
  below two candidate pairs. The rule returns the one pair, and its edge
  poses two images, which the prototype's member also refuses (it needs
  three).
- **An image that observes a cluster twice.** The prototype's pair
  correspondences keep the image's first observation of it
  (`numpy.intersect1d`); these calls keep its last.
- **A pixel with no ray.** The prototype's binding call raises on a pixel
  whose ray is not finite; `ray_rotation_edges` leaves that correspondence
  out of the fit and in the near field.

### Errors

Every call returns `RotationOnlyError` for input it cannot use, never a
panic: arrays of different lengths, decreasing `cluster_indexes` (the pair
table's and the edge builders' clusters are contiguous runs), a position that
is not finite, a focal or `max_error_px` that is not finite and positive, an
image or camera index out of range, a pair that names an image the
observations do not name (homography edges) or that has no `camera_indexes`
entry (ray edges), a pair that joins an image to itself or repeats an earlier
one in either order, a pair table's mean displacement that is not finite or
is negative, an image diagonal or displacement fraction that is not finite or
is negative, a ray edge setting out of its range (`max_correspondences` 0,
`samples` 0 or above 65,536), a camera with a rolling shutter the projection
cannot apply or a focal length that is not finite and positive, a rotation
that is not a rotation (an entry that is not finite, or `RᵀR` off the
identity or the determinant not positive, to within `1e-6`), an edge joining
an image to itself, edge weights that are not one finite positive value per
edge, a posed image listed twice, and a cancelled `Progress` given to any
call that takes one. An image index a call sizes a per-image table by is
refused at `MAX_ROTATION_IMAGES` (2²⁷), and a cluster index the fit sizes its
bearings by at `MAX_ROTATION_ONLY_CLUSTERS` (2²⁷); a table that cannot be
allocated is `OutOfMemory`. `average_rotations` sizes its tables by the
images its edges name, not by the largest index, so it needs no such limit.
The bindings raise `ValueError`, and `InterruptedError` for a cancellation.

### Python

```python
covisible_image_pairs(cluster_indexes, image_indexes, positions_xy, *,
                      progress=None)
    -> {"image_pairs" (P, 2) uint32, "shared_clusters" (P,) uint32,
        "mean_displacements_px" (P,)}

rotation_edge_candidates_by_displacement(
    image_pairs, shared_clusters, mean_displacements_px, image_diagonal_px, *,
    min_shared_clusters=25, min_displacement_fraction=0.05,
    partners_per_image=3)
rotation_edge_candidates_by_shared_clusters(
    image_pairs, shared_clusters, mean_displacements_px, image_count, *,
    min_pairs=120, pairs_per_image=4, min_shared_clusters_floor=8,
    min_shared_clusters_ceiling=30)
    -> {"image_pairs", "shared_clusters", "mean_displacements_px",
        "min_shared_clusters" int, "min_mean_displacement_px" float}

homography_rotation_edges(cluster_indexes, image_indexes, positions_xy,
                          image_pairs, width, height, f0, *, seed=0,
                          progress=None)
    -> {"image_pairs" (E, 2) uint32, "rotations" (E, 3, 3),
        "offsets" (E + 1,) int64, "cluster_indexes" (M,) uint32,
        "positions_a" (M, 2), "positions_b" (M, 2), "far_field" (M,) bool}

ray_rotation_edges(cameras, camera_indexes, cluster_indexes, image_indexes,
                   positions_xy, image_pairs, *, max_error_px=3.0,
                   max_correspondences=600, min_inliers=20, samples=256,
                   seed=0, progress=None)
    -> homography_rotation_edges' keys and "inlier_counts" (E,) int64

average_rotations(image_pairs, rotations, *, weights=None, progress=None)
    -> {"image_indexes" (N,) uint32, "rotations" (N, 3, 3),
        "root" int | None, "sweeps" int}

fit_rotation_only(cameras, camera_indexes, posed_images, rotations,
                  cluster_indexes, image_indexes, positions_xy, max_error_px,
                  *, progress=None)
    -> {"bearings" (C, 3), "residuals_px" (n_obs,), "refused" (n_obs,) bool}
```

The pair table's keys are the rules' first three arguments, so a rule is
called as `rule(**table, image_diagonal_px=…)`. An edge's correspondences are
rows `offsets[e]:offsets[e + 1]` of the correspondence arrays.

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

The ray edges need no conversion: `CameraIntrinsics::pixel_to_ray` gives
canonical rays, so the rotation fitted between them is canonical.

## Mechanism

### The pair table

One pass over the cluster runs builds the shared-cluster count and mean
feature displacement of every covisible image pair, as the focal vote's pair
tables do: each cluster keeps one position per member image (the last
observation wins) and contributes every pair of its distinct member images,
adding one to the pair's count and the pixel distance between the two
positions to its summed displacement. The table is made here rather than read
from the sampled `ClusterCovisibility` tables, because a single sampled member
pair per cluster undercounts covisibility far enough to leave too few pairs
with the 25 shared clusters `rotation_init`'s rule requires, on exactly the
parallax-poor captures this method exists for.

### Candidate pairs

**By displacement** (`rotation_init`'s rule): each image proposes its 3
covisible partners of largest mean displacement among those with at least 25
shared clusters and a mean displacement of at least `0.05 × diagonal`. The
cap is on what an image proposes, not on its edges: an image also gains every
pair a partner proposes, so it can end with more than 3 edges, and a
candidate that fails validation is not replaced by the next partner. Each
pair is tried once, in a fixed order: by image, then by displacement
descending, then by partner. Large displacement is what conditions a
homography's rotation: two images turned further apart give a rotation that a
pixel of noise moves less.

**By shared clusters** (the seed prototype's rule): the budget is
`max(120, 4 × image_count)` pairs. The shared-cluster floor is the count of
the pair at the budget's rank, ranked by shared clusters descending (0 when
there are fewer covisible pairs than the budget), clamped to `[8, 30]`. The
pairs at or above the floor are tried by shared clusters descending, ties by
their lower image and then their higher, at most the budget of them. The
budget is stated per image because a skeleton over `n` images needs `n − 1`
surviving edges, and a fixed budget concentrated in one neighbourhood chains
only that neighbourhood. The floor is read off the data because a coarse
subset of a capture's clusters spread over hundreds of images leaves a few
shared clusters on almost every pair, so a fixed floor of 30 would leave
none; at 8 a pair still has enough rays to measure a rotation.

### Homography rotation edges

Per pair tried: estimate the homography over the pair's shared-cluster
correspondences, in coordinates centred on the principal point, with
[`estimate_homography`](focal-vote.md#homography-estimation) at an inlier
gate of 3 px of symmetric transfer error; require at least 12 inliers;
validate it as a conjugate rotation at `f0` by the orthogonality residual
(`< 0.12`; a homography of a finite plane never passes). A validated edge
stores the polar-orthogonalized `K⁻¹ H K`, conjugated into the canonical
frame, and its inlier partition: H-inliers are the edge's far field,
H-outliers its near field.

### Ray rotation edges

Per pair tried: each shared cluster's two pixels become unit rays through the
two images' cameras, and a correspondence either of whose pixels has no
finite ray is left out of the fit and put in the near field. When more than
600 remain, the fit reads an even stride of 600 of them, the indexes
`⌊i (n − 1) / 599⌋` with the last at `n − 1`, as `numpy.linspace` gives
them. [`fit_ray_rotation`](relative-pose.md) fits a rotation of the rays
with 256 three-ray samples from seed 0, at the angular bound `3 px / f`, `f`
the largest focal length of the two cameras, and the pair is an edge when at
least 20 rays agree. The bound carries the pixel tolerance through the lens's
local scale: for an equidistant fisheye `f` is the pixels per radian along
the radius at every radius, and for a pinhole it is that scale at the centre
and less than it elsewhere, so off the axis of a pinhole the bound admits a
ray whose pixel is more than 3 px off, by `1 / cos² θ` along the radius at
`θ` off axis.
Rays are directions, so a fisheye's rays past 90° off axis take part like any
other, and the far field is the clusters the rotation explains, points at
infinity under the model.

The edge's inlier count is the fit's consensus among the rays it read, which
is its weight for the averaging. Its far field is every correspondence whose
angular residual under the fitted rotation is below the bound, the same
residual the fit scores with, so over the rays the fit read it is the fit's
own inlier mask, and with no more than 600 correspondences its size is the
inlier count.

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
one, and `ray_rotation_edges` returns it. The weights enter both halves,
because both halves otherwise treat a barely supported edge like a strong
one.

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
and it is refused when that is not below `max_error_px`. A bearing the
camera does not see is refused at an infinite residual, by the rule pose
refinement uses ([absolute-pose.md](absolute-pose.md) § Definitions,
"Seen"): one behind a perspective camera (`z ≥ 0` in the canonical frame),
one 90° or more from the observation's ray for a ray-path model, which
images past 90° off axis, one observed at a pixel the lens maps no ray to,
or one outside the lens model's domain, as `CameraIntrinsics::ray_to_pixel`
says. The ray test refuses a bearing on the far side of the observation's
ray, which the equidistant family would otherwise project onto the
principal point when the observation is there. A cluster whose rays sum to
zero has no bearing (`NaN`), and its observations are refused. An
observation in an image that is not posed takes no part: its residual is
`NaN` and it is not refused.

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
bit. `rotation_init` calls the same averaging over its own image count.

`rotation_init` builds the pair table through a crate-private form that also
hands back the per-image cluster lists built in the same pass, which its
homography edges and translation growth read, and validates its candidates
through a crate-private form of the homography edges over those lists.
`rotation_init`'s output is the same bit for bit as when the rule and the
table were inside the edge builder: the table sums each pair's displacements
in cluster order as before, and the rule orders the candidates as the
builder did.

## Testing

[tests.rs](../../../crates/sfmtool-core/src/geometry/rotation_only/tests.rs)
checks that the edge builders' per-image lists keep an image's last
observation of a cluster it observes twice, and, on a synthetic capture of a
near and a far cloud: that each homography
edge's rotation is within 0.3° of the true relative rotation and its far
field is the far cloud; that an edge keeps its pair's order; that the edges
are deterministic and the progress counts every pair; that a cancelled
`Progress` stops each call, an uncancelled one counts every observation of
the fit's two passes, and the averaging counts the sweeps it ran; that
averaging the edges gives every image's rotation to within 0.5°; that
averaging clearly beats tree propagation on a long noisy chain with skip
edges; that the largest component comes back in the caller's own sparse
image indexes, rooted at its highest-degree image, with exact relative
rotations; that without weights the tree is breadth-first; that with weights
the tree reaches an image through heavy edges rather than a light wrong one,
and the weighted mean lessens that edge's pull, while equal weights match
none and bad weights are refused; that the fit at the true rotations keeps
the far cloud and refuses the near; that its bearings do not depend on
observation order; that a bearing behind a perspective camera is refused
while a fisheye 100° off axis sees it, and a fisheye refuses a bearing on
the far side of its observation's ray; and that each refused input is an
error.
[pairs/tests.rs](../../../crates/sfmtool-core/src/geometry/rotation_only/pairs/tests.rs)
checks the pair table's counts, displacements, last-observation rule, order
and progress, each rule's order, floors and caps on hand-made tables, and
each refused input.
[ray_edges/tests.rs](../../../crates/sfmtool-core/src/geometry/rotation_only/ray_edges/tests.rs)
checks that the stride matches `numpy.linspace`; that on the pinhole capture
each ray edge is within 0.3° of the true rotation, with its far field the far
cloud and its inlier count the far field's size; that above the cap the fit
reads a stride while the far field is judged over every correspondence; that
on a fisheye capture turned 35° per image the edges are within 0.2° and their
far fields hold rays past 90° off axis, and the whole composition (candidates
by shared clusters, ray edges, averaging weighted by inlier counts, the fit)
poses every image within 0.2° and keeps the far field; that a pair mixing a
pinhole and a fisheye reads each through its own camera; determinism,
progress and cancellation; and each refused input.
[test_rotation_only_rust_bindings.py](../../../tests/rust_bindings/geometry/test_rotation_only_rust_bindings.py)
runs the calls in a row through the bindings and checks their layouts, the
pair table's numbers against a count in Python, both rules, and the errors.

## Non-goals

- Rejecting edges in the averaging, or a robust loss in it.
- Translations. A rotation-only start places every camera at one centre;
  [rotation-init.md](rotation-init.md) grows translations from the near
  field, and the [baseline-direction](baseline-direction.md) and
  [translation-averaging](translation-averaging.md) operations read them from
  refused rows.
- A combined call. The pieces stay separate; a combination with opinions
  about which rule and which builder to use is built on top of them.
