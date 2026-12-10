# Resecting Images Most Correspondences First

## Purpose

Incremental Structure-from-Motion adds images to a reconstruction one at a
time. Between two of its bundle adjustments, a growth loop repeatedly takes
the image that sees the most 3D points already placed, finds that image's
camera pose from those 2D-3D correspondences (resection), checks the pose
against the poses accepted so far, and triangulates the points the new image
gives a second view, so that the next image has more points to be resected
against. This operation is that registration, as one call: it resects images
in order of most correspondences first, up to a limit, and sets aside each
image whose resection fails or falls under the acceptance gate. The caller
runs its adjustment between calls and decides what to do with the images set
aside.

It is one of the pieces of reconstruction growth
([reconstruction-growth.md](reconstruction-growth.md)), a composite built from
the growth steps ([growth-steps.md](growth-steps.md)) and the ladder of
`resect_pose` ([absolute-pose.md](absolute-pose.md) § "Resect a pose"), and
it reads and writes the state every piece shares (observations, points with
their placed, unplaced and point-at-infinity rules, and poses), defined in
[reconstruction-growth.md](reconstruction-growth.md) § "The state a growth
loop holds". `grow_reconstruction` registers its images through it
([grow-reconstruction.md](grow-reconstruction.md)), and so can a loop
written in Python, or a pipeline that adds new images to a finished
reconstruction.

## Rust API

The function is in
[most_correspondences_first.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/most_correspondences_first.rs),
re-exported from `sfmtool_core::geometry`, and bound as
`sfmtool.geometry.resect_images_most_correspondences_first` by
[most_correspondences_first.rs](../../../crates/sfmtool-py/src/geometry/most_correspondences_first.rs).

```rust
pub struct MostCorrespondencesFirstOptions {
    pub min_correspondences: usize,    // 8: stop when the best candidate has fewer
    pub accept_gate: f64,              // 0.35: × the median accepted fraction
    pub max_resected: Option<usize>,   // None: stop after this many resections
    pub max_init_poses: usize,         // 3: neighbour poses a failed RANSAC refines from
    pub resect_pose: ResectPoseOptions, // each resection's, seed included
}

pub struct MostCorrespondencesFirstResection {
    pub resected: Vec<u32>,            // the images posed, in order
    pub inlier_fractions: Vec<f64>,    // parallel to `resected`
    pub rejected: Vec<u32>,            // the images tried and not posed, in order
    pub limit_reached: bool,           // stopped at `max_resected`
}

pub fn resect_images_most_correspondences_first(
    camera: &CameraIntrinsics,
    point_indexes: &[u32],               // nondecreasing
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    images: Option<&[bool]>,             // the candidates; None for every image
    quaternions: &mut [UnitQuaternion<f64>], // one pose per image
    translations: &mut [Vector3<f64>],
    posed: &mut [bool],
    points: &mut [[f64; 3]],
    point_at_infinity: Option<&mut [bool]>,
    accepted_inlier_fractions: &[f64],   // the gate's median starts from these
    covisibility: Option<&ClusterCovisibility>,
    options: &MostCorrespondencesFirstOptions,
    progress: &Progress<'_>,
) -> Result<MostCorrespondencesFirstResection, GrowthStepError>;
```

**Why it is shaped this way.** Every argument is data, and the state it
changes is the arrays the other pieces read and write, so a loop passes the
same arrays to this call, to the adjustment step and to the growth steps.
Nothing persists inside the call from one call to the next: the gate's
history is the caller's `accepted_inlier_fractions`, which the call reads and
whose continuation it returns as `inlier_fractions`, and the images it set
aside come back as `rejected`. So a call with `max_resected` of one, repeated
with the fractions carried, gives the bits of one call with no limit, and a
caller that adjusts every few images calls it with a limit, adjusts, and
calls it again.

What a rejected image means is the caller's to decide. The call tries each
image at most once and reports the ones it set aside; `grow_reconstruction`
defers them, leaving them out of its next calls until an adjustment re-arms
them, and a loop that has no retry blocks them for good. Which images are
candidates is the caller's `images` mask, as it is the count's in
[growth-steps.md](growth-steps.md), so a caller leaves out the images it has
deferred, or offers only a pool another stage nominated; a posed image is
never a candidate. The gate takes the caller's accepted fractions rather than
a threshold so that its median is over every image the loop has accepted,
across calls and across the poses the caller accepts by other means, such as
`grow_reconstruction`'s verified force-accepts. The retry, the
force-accept, the adjustments and their windows and the finishing release
stay outside it, in the caller: they are policies one loop chooses and
another does not.

`covisibility` is the shared-point count matrix of the images
([cluster-covisibility.md](../features/cluster-covisibility.md)), built once
by the caller from the clusters (`ClusterCovisibility::from_clusters`, or
`from_matches` on a `.matches` file) and passed to every call, because
building it costs a pass over every pair of images in every cluster, which a
loop that calls this every few images would pay again each time. It only
ranks the posed images whose poses a failed RANSAC refines from; without it,
the one initial pose is the lowest-indexed posed image's.

The result names images by `u32`, as `image_indexes` does.

**Example: a loop that adjusts every three images.** The same shape as the
loop in [reconstruction-growth.md](reconstruction-growth.md) § "A loop
written from the pieces", with this call in place of its count, gather,
resection and triangulation:

```rust
let mut accepted: Vec<f64> = Vec::new();
let mut blocked = vec![false; posed.len()];
loop {
    let candidates: Vec<bool> = blocked.iter().map(|&b| !b).collect();
    let round = resect_images_most_correspondences_first(
        &camera, &point_indexes, &image_indexes, &uv, Some(&candidates),
        &mut quaternions, &mut translations, &mut posed,
        &mut points, Some(&mut at_infinity),
        &accepted, Some(&covisibility),
        &MostCorrespondencesFirstOptions { max_resected: Some(3), ..Default::default() },
        &progress,
    )?;
    accepted.extend(&round.inlier_fractions);
    for &i in &round.rejected {
        blocked[i as usize] = true;
    }
    if !round.limit_reached {
        break;
    }
    // Adjust the posed images, then place again the points the adjustment
    // left unplaced.
    let adjusted = bundle_adjust_point_subset(/* … */ &progress)?;
    at_infinity = adjusted.point_at_infinity;
    triangulate_unplaced_points(
        &camera, &point_indexes, &image_indexes, &uv,
        &quaternions, &translations, &posed, &mut points, Some(&mut at_infinity),
    )?;
}
```

## One round

Each round of the call, in order:

1. **Limit.** When it has resected `max_resected` images it stops, with
   `limit_reached`. This is checked before anything else, so a call with a
   limit of 0 changes nothing.
2. **Cancellation.** It checks `progress` and stops with
   `GrowthStepError::Cancelled` when it was cancelled; the images resected
   before that stay posed in the arrays.
3. **Count.** It counts each candidate's observations of finite points, as
   `count_observations_of_finite_points` does, a candidate being an image the
   `images` mask marks that is not posed and that this call has not tried.
4. **Choice and floor.** It takes the candidate with the largest count, the
   lowest index among ties, and stops, without `limit_reached`, when that
   count is 0 or under `min_correspondences`.
5. **Gather and resect.** It gathers the image's correspondences as
   `gather_image_correspondences` does and resects them by `resect_pose`'s
   ladder with `options.resect_pose`. Every image is resected with the same
   seed. The initial poses the ladder refines from when RANSAC gives no
   consensus of `min_consensus` are those of up to `max_init_poses` posed
   images, ranked by how many points they share with the image (ties by
   index, an image that shares none left out); when that ranking gives none,
   as without `covisibility`, the one initial pose is that of the
   lowest-indexed posed image, and with `max_init_poses` of 0 there is none.
6. **Gate.** The resection is rejected when it gives no pose, or when the
   accepted fractions (the caller's, then this call's) are not empty and its
   inlier fraction is under `accept_gate ×` their median
   ([numeric](../../../crates/sfmtool-core/src/numeric.rs)'s `median`). With
   no accepted fraction the resection is ungated, which leaves the first
   resection after a seed ungated. A rejected image is added to `rejected`,
   is not tried again in this call, and its pose is left as it was.
7. **Pose and triangulate.** Otherwise its pose is written, it is marked
   posed, its fraction is added to `resected`'s `inlier_fractions` and to the
   gate's median, and the unplaced points that two or more posed images see
   are triangulated as `triangulate_unplaced_points` does, clearing their
   `point_at_infinity` flags. It then reports the count of posed images.

Only finite points are counted and gathered, so a direction (a row
`point_at_infinity` marks) is neither a correspondence nor written: the
triangulation writes unplaced rows only.

## Errors and cost

The call checks its input before computing anything and returns a
`GrowthStepError`: `Length` when `image_indexes` or `uv` is not as long as
`point_indexes`, `translations`, `posed` or `images` is not as long as
`quaternions`, or `point_at_infinity` is not as long as `points`;
`PointIndex` or `ImageIndex` for an index not below its count;
`PointIndexesDecrease`; `Camera` for a rolling shutter the projection cannot
apply; `CovisibilityImageCount` when `covisibility` covers another number of
images than `quaternions` holds; `NonFinitePose` for a posed image whose
quaternion or translation has a component that is not finite (the pose of an
image that is not posed is not read); `AcceptGate` for a gate that is
negative or not finite; and `AcceptedInlierFraction` for an accepted fraction
outside `0..=1`. `Cancelled` is the cancellation above. The binding raises
`Cancelled` as `InterruptedError` and the others as `ValueError`.

Every array the call allocates is sized by the length of one of the caller's
arrays (one entry per image, per observation or per accepted fraction), so it
takes no count to bound. Each round costs one pass over the observations for
the count, one over the image's observations for the gather, the resection,
and one pass over the observations for the triangulation; a call over many
images runs RANSAC once per image, so it takes a `Progress` and reports a
count of posed images, in the unit `image`, out of every image, after each
resection. The count is of every posed image, not of this call's, so that a
loop calling it repeatedly under one phase reports one count that rises from
its seed to its end, as `grow_reconstruction`'s `Register images` phase does.

## Python bindings

`sfmtool.geometry.resect_images_most_correspondences_first(camera,
point_indexes, image_indexes, uv, quaternions_wxyz, translations, posed,
points, *, point_at_infinity=None, images=None,
accepted_inlier_fractions=None, covisibility=None, min_correspondences=8,
accept_gate=0.35, max_resected=None, max_init_poses=3, min_consensus=12,
seed=0, refine_on_consensus=True, progress=None)` returns a dict of
`quaternions_wxyz`, `translations`, `posed`, `points`, `point_at_infinity`
(`None` when it was not given), `resected` and `rejected` (`int64` image
indexes), `inlier_fractions` and `limit_reached`. It returns copies and
changes no argument: the pose rows of the resected images are written and
every other row is the caller's. As `triangulate_unplaced_points` does, it
takes a posed image's quaternion as given and refuses one whose norm is not
1 within `1e-9`, so its triangulations are that step's bit for bit; the row
of an image that is not posed is not read. `covisibility` is a
`sfmtool.matching.ClusterCovisibility`. `progress` follows
[python-progress.md](../../python-progress.md), with `progress=None` for no
reporting.

```python
accepted, blocked = [], np.zeros(n_img, bool)
while True:
    out = resect_images_most_correspondences_first(
        camera, point_indexes, image_indexes, uv, quaternions, translations, posed,
        points, images=~blocked, accepted_inlier_fractions=np.asarray(accepted),
        max_resected=3,
    )
    quaternions, translations = out["quaternions_wxyz"], out["translations"]
    posed, points = out["posed"], out["points"]
    accepted += list(out["inlier_fractions"])
    blocked[out["rejected"]] = True
    if not out["limit_reached"]:
        break
    ...  # adjust, then triangulate_unplaced_points
```

## Testing requirements

- Rust
  ([most_correspondences_first/tests.rs](../../../crates/sfmtool-core/src/geometry/reconstruction_growth/most_correspondences_first/tests.rs)),
  on a synthetic orbit of ten images with two seeded: every image is resected
  near its true pose; each image taken is the candidate with the largest
  count when it is taken, the lowest index among ties, and replaying the
  order with the steps gives the call's bits; calls with a limit of one,
  carrying the accepted fractions, give the bits of one call with no limit;
  the call stops at the limit (a limit of 0 changes nothing) and under the
  floor (a floor one above the best count resects nothing and the best count
  resects); an image the `images` mask leaves out is not tried; the first
  resection is ungated and with the caller's fractions it is gated, a
  rejected image is reported once and not tried again, and its pose is left
  as it was; after a resection every point two posed images see is placed and
  every point placed before keeps its bits; a direction is not counted,
  gathered or written; with a RANSAC consensus floor no image reaches, no
  image is resected without initial poses and the neighbours' poses give the
  true pose; the progress counts the posed images, a `Progress` gives the
  bits it gives without one, and a cancellation before the call or after the
  first resection stops it with `Cancelled`; and each `GrowthStepError` is
  returned with nothing computed.
- `grow_reconstruction` registers its images through the call, and its
  output is the same, bit for bit, as when it ran the same rounds inline:
  the growth tests run unedited
  ([grow-reconstruction.md](grow-reconstruction.md) § "Testing
  requirements").
- Python
  ([test_most_correspondences_first_rust_bindings.py](../../../tests/rust_bindings/geometry/test_most_correspondences_first_rust_bindings.py)):
  on the seoul bull and Kerry Park v02 ground truths, with poses held as
  quaternions, the binding equals, bit for bit, the loop of
  [reconstruction-growth.md](reconstruction-growth.md) § "A loop written from
  the pieces" written in Python on the growth step bindings and
  `resect_pose`, with that loop's floor, gate, set-aside images and limit;
  the binding changes none of its arguments; and it raises `ValueError` for
  refused input and `InterruptedError` for a cancelled `Progress`.

## Non-goals

The adjustment between resections, the retry of the images set aside, a
force-accept of one of them, and the order of anything but most
correspondences first are the caller's policy, not this call's: a loop that
needs another order writes it from the growth steps.
