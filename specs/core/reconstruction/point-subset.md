# Point Subset

A reconstruction can hold far more points and observations than some uses of
it need. A bundle adjustment solves every point and observation it is given at
once, so its cost grows with them, and it needs only enough well-spread
observations in each image to hold each pose. A reconstruction committed to the
repository as a test fixture should be small, and should still show the same
errors as the solve it was cut from. This operation chooses such a subset: at
most a number of points, at most a number of observations in each image, at
least a number of observations in each image where the image has them, with the
points taken in an order the caller chooses. It returns which points and which
observations to keep; a second call builds the reconstruction those choices
describe.

It is a **subtraction, not a solve**, like
[prune-covered-observations.md](prune-covered-observations.md): no point,
camera or pose moves.

## Rust API

The selection is the free function `select_point_subset_of_tracks` over track
arrays, which the inherent method `SfmrReconstruction::select_point_subset`
calls on the reconstruction's own tracks; the filter is an inherent method on
`SfmrReconstruction`. All three are in
[point_subset.rs](../../../crates/sfmtool-core/src/reconstruction/point_subset.rs),
bound as `select_point_subset_of_tracks`,
`SfmrReconstruction.select_point_subset` and
`SfmrReconstruction.filter_observations_by_mask` on `sfmtool.reconstruction`
([point_subset.rs](../../../crates/sfmtool-py/src/reconstruction/point_subset.rs)).
`sfm xform --select-points`
([select-points-command.md](../../cli/reconstruction/xform/select-points-command.md))
runs the method and the filter.

```rust
pub enum PointOrder {
    Rank(Vec<f64>),        // one number per point, lower first, ties by index
    Random { seed: u64 },  // a seeded random order
    Spread { seed: u64 },  // coarse to fine over the space the points occupy
}

pub struct PointSubsetOptions {
    pub max_points: Option<usize>,                 // default None
    pub max_observations_per_image: Option<usize>, // default None
    pub min_observations_per_image: usize,         // default 20
    pub min_track_length: usize,                   // default 2
    pub images: Option<Vec<bool>>,                 // default None: every image
}

pub struct PointSubset {
    pub keep_point: Vec<bool>,       // one per point
    pub keep_observation: Vec<bool>, // one per row of the track arrays
    pub report: PointSubsetReport,
}

pub struct PointSubsetReport {
    pub points_eligible: usize,
    pub infinity_points_eligible: usize,
    pub points_kept: usize,
    pub infinity_points_kept: usize,
    pub points_kept_for_coverage: usize,
    pub observations_kept: usize,
    pub images_below_minimum: Vec<u32>,
}

pub struct PointSubsetTracks<'a> {
    pub point_indexes: &'a [u32], // one per row, rows sorted by point
    pub image_indexes: &'a [u32], // one per row
    pub point_count: usize,
    pub image_count: usize,
    pub positions_xyzw: Option<&'a [[f64; 4]]>, // one per point; Spread needs them
}

pub fn select_point_subset_of_tracks(
    tracks: &PointSubsetTracks<'_>,
    order: &PointOrder,
    options: &PointSubsetOptions,
    progress: &Progress<'_>,
) -> Result<PointSubset, PointSubsetError>;

pub const DEFAULT_MIN_OBSERVATIONS_PER_IMAGE: usize = 20;
pub fn default_min_observations_per_image(max_observations_per_image: Option<usize>) -> usize;

impl SfmrReconstruction {
    pub fn select_point_subset(
        &self,
        order: &PointOrder,
        options: &PointSubsetOptions,
        progress: &Progress<'_>,
    ) -> Result<PointSubset, PointSubsetError>;

    pub fn filter_observations_by_mask(
        &self,
        keep_point: &[bool],
        keep_observation: &[bool],
        progress: &Progress<'_>,
    ) -> Result<SfmrReconstruction, PointSubsetError>;
}
```

The selection returns masks rather than a reconstruction because its first
caller, a bundle adjustment choosing its working set, solves on the rows the
masks name and has no use for a second value. A caller that wants the smaller
reconstruction, as `sfm xform --select-points` does, hands the masks to
`filter_observations_by_mask`, which also takes masks from anywhere else.
`bundle_adjust_point_subset`
([point-subset-adjustment.md § "The adjustment step"](../geometry/point-subset-adjustment.md#the-adjustment-step))
is the first of those as one call: it runs this selection on a growth loop's
observation arrays, adjusts over the rows it keeps, and scores the result.

The order is an argument of its own, not an option, because it is the one
choice with no default: the two uses need opposite orders.

The selection reads only each row's point and image, the point and image
counts, and, for the spread order and the infinity counts, the positions. The
free function takes just those, because a solver choosing a bundle
adjustment's working set mid-solve holds its tracks as arrays and has no
`SfmrReconstruction`: some of its images are not yet posed and some of its
points not yet triangulated, and building a reconstruction for each adjustment
would be work done only to be read back. The method gives what the function
gives on the reconstruction's `tracks`, `image_count()` and positions.

- The rows are sorted by point index, as a `.sfmr` holds them, so each point's
  rows are one run; a point can have none, and is then not eligible.
- A position is homogeneous `(x, y, z, w)`. A point with `w = 0` is at
  infinity and its `(x, y, z)` is a unit direction, as a `.sfmr` holds it; any
  other point sits at `(x, y, z) / w`.
- Without positions no point is known to be at infinity, so the report counts
  none there: `infinity_points_eligible` and `infinity_points_kept` are 0. The
  random and rank orders read no position, so their masks are the same as with
  positions.

```rust
let tracks = PointSubsetTracks {
    point_indexes: &point_indexes, // e.g. 0, 0, 1, 1, 1, 2, 2
    image_indexes: &image_indexes,
    point_count,
    image_count,
    positions_xyzw: None,
};
let subset = select_point_subset_of_tracks(
    &tracks,
    &PointOrder::Rank(rank),
    &PointSubsetOptions {
        max_points: Some(2000),
        max_observations_per_image: Some(200),
        images: Some(posed),
        ..PointSubsetOptions::default()
    },
    &Progress::none(),
)?;
```

```rust
let options = PointSubsetOptions {
    max_points: Some(5000),
    max_observations_per_image: Some(300),
    ..PointSubsetOptions::default()
};
let subset = recon.select_point_subset(
    &PointOrder::Random { seed: 0 },
    &options,
    &Progress::none(),
)?;
let smaller = recon.filter_observations_by_mask(
    &subset.keep_point,
    &subset.keep_observation,
    &Progress::none(),
)?;
```

The selection reports three phases, `Find eligible points`, `Order points`
and `Select points`, with a count of the points walked in the third; the
filter reports three, `Take out rows`, `Score points again`, with a count of
the `images` whose `.sift` file is read, where there are no inline keypoints,
and then of the `points` scored, and `Compute depth statistics`, with a count
of the `images` whose statistics are done. Both are
cancelled through `progress`: the filter reads the flag before each phase,
before each `.sift` read and between blocks of 65,536 observations, both of the
points it scores and of the depth statistics. The bindings take a `sfmtool.progress.Progress`
and run on the calling thread unless it has a handler
([python-progress.md § "How a binding takes it"](../../python-progress.md#how-a-binding-takes-it)).

`PointSubsetError` names what was not usable: track arrays of different
lengths (`TrackArrayLengths`), an index not below its count
(`IndexOutOfRange`), rows not sorted by point (`TracksNotSorted`), positions
of the wrong length (`PositionsLength`), the spread order with no positions
(`SpreadWithoutPositions`), a point or image count above `u32::MAX`
(`CountTooLarge`), a rank of the wrong length
(`RankLength`) or holding a NaN (`RankNotANumber`), image flags of the wrong
length (`ImagesLength`), a cap of zero (`ZeroCap`), a minimum track length of
zero (`ZeroMinTrackLength`), a per-image floor above the per-image cap
(`MinimumAboveCap`), a mask of the wrong length (`MaskLength`), masks that
keep a point with none of its observations (`PointWithoutObservations`), a
`.sift` read that failed while scoring points again (`Reconstruction`), and a
cancelled call
(`Cancelled`). The bindings raise `InterruptedError` for the last, `OSError`
for a failed read and `ValueError` for the rest.

## Which order for which use

- **A bundle adjustment's working set** wants the best points: the ones whose
  tracks are long and agree, so the poses rest on trustworthy evidence. That
  ranking belongs to the caller, which knows what it trusts, so it is
  `PointOrder::Rank`: one number per point, taken lowest first.
- **A fixture cut from a solve** wants the opposite: a subset that shows the
  solve as it is. An order that prefers good points would make an uncorrected
  solve look better than it is, which defeats the fixture. `PointOrder::Random`
  places every point equally likely at every position, so the subset's
  distribution of reprojection error, track length or any other per-point
  quantity matches the whole in expectation. `PointOrder::Spread` takes the
  points so that every prefix covers the space the points occupy, which keeps a
  sparsely reconstructed region represented in a small subset, at the cost of
  taking a larger share of the points in sparse regions than they hold. It reads
  no error or track length, so it does not prefer good points either; whether
  the regions it favours are better or worse than the rest depends on the scene.

## How a selection runs

**Restrict first.** The selection works in the images `images` marks. An
observation in another image is never kept, and a point is **eligible** when it
has at least `min_track_length` observations in the marked images. Only
eligible points are ordered. Restricting to the images before truncating to the
cap matters when the images are a small window of a larger reconstruction: a
cap applied to the whole reconstruction's order is a fixed set of points, and a
window whose own points all rank below that set would be left with none.
Truncating within the window keeps the window supplied wherever it has
observations at all, at the same cap.

**The main pass.** The eligible points are walked in the order. A point is
taken when at least `min_track_length` of its observations are in marked images
that are still under `max_observations_per_image`; it keeps those observations,
and its observations in full images are dropped. Two observations of one point
in one image need two places. A point that cannot keep `min_track_length`
observations is passed over and costs no image anything, so no kept point has a
short track and no image's places go to a point that is then dropped. The pass
stops once `max_points` points are taken. Each image therefore keeps the
observations of the points earliest in the order.

**The coverage pass.** A cap on the point count does not look at images, so an
image whose points come late in the order can end with few observations or
none. After the main pass, each marked image, in index order, that has fewer
than `min_observations_per_image` kept observations takes the points not yet
taken that it observes, in the order and by the same rule, until it reaches the
floor or runs out. A point taken for one image also keeps its observations in
other images with room. These points can take the point count past
`max_points`: the floor is kept over the cap, because an image with too few
observations has an unconstrained pose, which a bundle adjustment cannot solve
and a fixture would misrepresent. They are counted in
`points_kept_for_coverage`. An image still under the floor after the pass has
no more observations of eligible points to give; it is listed in
`images_below_minimum`.

The coverage pass leans toward long tracks: a point seen in many images is a
candidate of many starved images, so it is more likely to be taken than a point
of the same place in the order with a short track. Track length goes with
reprojection error, in a direction that depends on the scene, so the error
distribution moves too. Over 40 seeds of random subsets of the `test-data`
ground truths, at a cap where the coverage pass took about a third of the kept
points, the kept points' mean place in the sorted errors (0.50 for no bias)
was 0.547 on `dino_dog_toy`, 0.532 on `kerry_park` and 0.488 on
`seattle_backyard`, and their mean track length 21.1 against 18.9 on
`dino_dog_toy` and 10.8 against 9.3 on `kerry_park`; with
`min_observations_per_image` at 0 every case was at 0.50 and the whole's
track length. A caller that needs the whole's distribution, such as a fixture
cut from a solve, sets the floor to 0, or sets the cap high enough that the
coverage pass takes little: at a share of 2% the shift was gone.

The default floor of 20 observations comes from the pose: six degrees of
freedom and two equations per observation make three points the minimum, and
twenty hold a pose with several times that, so one or two bad observations do
not decide it. The floor cannot exceed the per-image cap.
`default_min_observations_per_image(cap)` is the floor for a caller that sets a
cap and no floor of its own: 20, or the cap where that is lower. The Python
bindings take it when `min_observations_per_image` is `None`, their
default, so a cap of 10 alone selects with a floor of 10, while a floor given
above the cap is refused.

**Points at infinity.** A point with `w = 0` is a direction. It is eligible,
ordered and taken like a finite point, since a track and its observations mean
the same whatever `w` is, and the report counts the eligible and kept points at
infinity apart from the finite ones. Only the spread order reads positions, and
it handles directions separately (below).

**Determinism.** The masks are a pure function of the tracks and positions,
the order and the options. Ranks tie by point index, the random
key of a point depends only on the seed and the point's index, every sort is by
a total key, and no clock, thread count or hash-map iteration decides anything.

## The spread order

The spread order lays a cubic grid over the finite eligible points and refines
it by halving, from one cell holding everything to cells 2^21 times smaller on
each axis. Each point gets the Morton code of its finest cell, which interleaves
the three cell coordinates' bits so that the cells of every coarser grid are
runs of consecutive codes. The order is built level by level: at each level,
every occupied cell that holds no point taken at a coarser level gives the one
of its points with the lowest random key, and the points one level gives are
taken in random-key order. Points left after the finest level, which share a
finest cell with a taken point, follow in random-key order. A prefix of the
order thus holds one point from each occupied cell of the coarsest grids, then
one from each cell of the next, so it reaches every part of the cloud before it
takes a second point from any part.

The grid covers the box from the 1st to the 99th percentile of each axis,
widened to a cube by its longest side. A few points far from the rest would
otherwise stretch the cube until the main cloud sat in a single cell at every
coarse level; a point outside the box sits in the box's outermost cells, with
the points nearest it. So an isolated outlier does not take a coarse cell of its
own, and is not taken early for being isolated.

Points at infinity are unit directions, so they get their own grid over the
cube from -1 to 1 on each axis and their own progressive order. The two orders
are then interleaved in proportion to their lengths: item `i` of a list of `n`
sits at `(i + 1/2) / n` of the way through, finite points first on a tie, so
every prefix holds finite points and directions in the proportion the eligible
points do.

## What the filtered value holds

`filter_observations_by_mask` keeps the points `keep_point` marks, renumbered
in their order, and the observations `keep_observation` marks; an observation
of a dropped point goes with its point. It works for both feature sources.

- Every per-point column travels with its point: position, colour, normal,
  patch frame, patch bitmap, patch surface, constraint. Every per-observation
  column travels with its observation: feature index, inline keypoint,
  confidence, readings, visibility bits. A point's reference observation moves
  with its row, or becomes `-1` when its row is dropped.
- The image set is unchanged.
- A point that lost an observation has its RMS reprojection error scored again
  over the observations it keeps, from the inline keypoints when the value
  carries them and otherwise from the `.sift` files of the images it is seen in.
  A point that kept every observation keeps its stored error.
- The depth statistics and histograms are computed again over the kept
  observations; no normal is filled in by that.
- Every kept point keeps at least one observation, since a `.sfmr` holds no
  point without one. Masks that keep a point and drop all its observations
  are refused with `PointSubsetError::PointWithoutObservations`, naming the
  point. Dropping such a point quietly was the alternative; it is refused
  instead because the caller's `keep_point` says the point stays, and a value
  numbered differently from what the caller asked would mislead it. The
  selection's own masks never do this.
- Masks that keep no point give a value with no points, whose depth
  statistics hold one empty entry per image; it saves like any other.

## Cost

The selection is linear in the observations, plus a sort of the eligible
points; the spread order adds about 22 passes over them, one per grid level,
and the coverage pass a sort of each image's candidate points. On the
ground truths in `test-data` (275 to 1243 points) the selection takes under a
millisecond. The filter
costs what the rescoring reads: nothing beyond the value when it carries
inline keypoints.

## Testing

[point_subset/tests.rs](../../../crates/sfmtool-core/src/reconstruction/point_subset/tests.rs)
checks that the point cap and the per-image cap hold and the masks agree, that a
point that cannot keep its minimum track is passed over and two observations in
one image need two places, that restricting to the images comes before the cap,
that the coverage pass tops up a starved image and reports one it cannot, that a
rank takes the lowest first with ties by index, that a seed fixes each order,
that a random subset's mean of a per-point quantity stays at the whole's, that a
spread subset of four points reaches four clusters a random one does not, that
points at infinity are counted and interleaved in proportion, the helpers of the
spread order, every error, cancellation, that the free function on a
reconstruction's arrays, with each finite position scaled by its `w`, gives what
the method gives, that without positions it gives the same masks and counts no
point at infinity, that a point with no rows is not eligible, every track-array
error, and that the filter carries keypoints
with their rows, rescores the points that lost an observation and recomputes the
depth statistics, that it reports its phases and counts and stops when
cancelled in any phase, that it refuses a kept point left with no observation, and that
an empty selection's value saves. The bindings are tested in
[test_point_subset_rust_bindings.py](../../../tests/rust_bindings/reconstruction/test_point_subset_rust_bindings.py),
including that `select_point_subset_of_tracks` on a reconstruction's arrays
returns what the method returns and that a cap of 10 with no floor given
selects as a floor of 10 does. The doc example of
`default_min_observations_per_image` checks its three cases.
