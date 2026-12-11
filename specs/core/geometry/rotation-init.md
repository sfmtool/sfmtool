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
  one contiguous run. The kernel returns `None` for an array that decreases,
  and the binding raises `ValueError` on it.
- The image size `width × height`, shared by every image. It sets the
  principal point, at the image centre, and the image diagonal that the
  displacement gate in § 1 scales by.
- A focal `f0` in pixels, shared by every image, typically a focal-vote
  consensus.
- `RotationInitOptions`: a `seed` for the homography RANSAC, and the
  core's size bounds `min_images` and `max_images`.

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

The kernel builds the rotation edges with the rotation-only start's
`homography_rotation_edges`
([rotation-only-start.md](rotation-only-start.md#rotation-edges)) at its
`seed`: per image its 3 covisible partners of largest mean displacement among
those with at least 25 shared clusters and a mean displacement of at least
`0.05 × diagonal`, each validated as a conjugate rotation at `f0`. A
validated edge stores `R_ij` and its inlier partition: H-inliers are the
edge's far field, H-outliers its near field.

### 2. Global rotations

`average_rotations` ([rotation-only-start.md](rotation-only-start.md#averaging))
over the edges gives the rotations of the largest connected component of the
edge graph, by spanning-tree propagation from the highest-degree image and
chordal rotation averaging until the largest update falls below 0.1° or 20
sweeps. The call fails below `min_images` (default 8) images in that
component.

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
budget (`max_images`, default 14). Finish with one staged bundle
adjustment (full default schedule) over the posed set at fixed `f0`.

That adjustment starts the far field at infinity, over a mask the kernel
builds itself as the deduplicated union of the H-inlier clusters of the
component's validated edges. The mask is not optional and not the
caller's to supply: with the far clusters started as finite points, a
dominant far cloud rewards baseline collapse, and LM reduces the scale
toward a zero baseline, where the core degenerates to a panorama. Each staged
round is individually well behaved, and the reductions add up across the
rounds. Started as
directions, the far clusters sit at zero inverse depth, where they carry no
translation column. The adjustment runs with the default crossing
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
and each posed image's surviving inlier fraction from the final adjustment.
The far-field mask the adjustment starts from is internal.

The kernel returns `None` when:

- the arrays are empty, or their lengths differ (the binding raises
  `ValueError` on differing lengths instead);
- `f0` is not finite and positive, or `max_images < 2`;
- the edge builder refuses the observations: `cluster_indexes` decreases, a
  position is not finite, or an image index is at or above
  `MAX_ROTATION_IMAGES` (2²⁷);
- no rotation edge validates;
- the largest connected component of the edge graph has fewer than
  `min_images` images, or fewer than 2;
- the seed edge has fewer than 10 near-field correspondences, or its
  near rows give no usable translation direction;
- fewer than 10 of the seed's near-field correspondences triangulate in
  front of both cameras under either sign of the translation.

## Binding

`rotation_init` lives in
[rotation_init.rs](../../../crates/sfmtool-core/src/geometry/rotation_init.rs),
bound as `sfmtool.geometry.rotation_init` by
[rotation_init.rs](../../../crates/sfmtool-py/src/geometry/rotation_init.rs).
It builds on the rotation-only start's `homography_rotation_edges` and
`average_rotations` ([rotation-only-start.md](rotation-only-start.md)),
rotation-locked resection
([rotation-locked-resection.md](rotation-locked-resection.md)), and the
staged bundle adjustment ([bundle-adjustment.md](bundle-adjustment.md)).

```rust
// sfmtool_core::geometry::rotation_init
pub struct RotationInitOptions {
    pub seed: u64,         // default 0
    pub min_images: usize, // DEFAULT_MIN_IMAGES = 8
    pub max_images: usize, // DEFAULT_MAX_IMAGES = 14
}

pub fn rotation_init(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    width: u32,
    height: u32,
    f0: f64,
    options: &RotationInitOptions,
) -> Option<RotationInit>
```

The observations, image size and focal describe the capture and have no
default, so they stay arguments. `RotationInitOptions` holds the caller's
choices of how the call runs, and its `Default` holds the values above. The
binding keeps them as keyword arguments with the same defaults.

```python
rotation_init(cluster_indexes, image_indexes, positions_xy,
              width, height, f0, *, seed=0,
              min_images=8, max_images=14)
    -> {"image_indexes", "quaternions_wxyz", "translations",
        "points", "point_at_infinity", "inlier_fractions"} | None
```

## Testing requirements

- Synthetic far-field-rich scene (near cloud + distant cloud, known
  poses): rotations recovered to sub-degree. The edges and the averaging
  have their own tests ([rotation-only-start.md](rotation-only-start.md#testing)).
- Seed and growth: recovered translations and structure match ground
  truth up to similarity on synthetic data; growth stops at
  `max_images`; a component below `min_images` returns `None`.
- A capture with no valid rotation edges (all-parallax scene, every
  homography rejected by the orthogonality floor) returns `None`.
- The rows `point_at_infinity` marks are unit rows, and at least 80% of them
  are far-cloud clusters.
- Determinism under a fixed seed; binding parity; decreasing
  `cluster_indexes` return `None`.

## Non-goals

- Focal estimation (`focal_vote` owns it; `f0` is an input).
- Growing beyond the core budget or verifying against appearance —
  widening and photometric verification belong to the caller.
- Loop-closure detection beyond what rotation averaging over the edge
  graph already provides.
