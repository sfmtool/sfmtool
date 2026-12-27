# Image Subset Consensus

An image subset consensus places every camera of a reconstruction from several
small adjustments instead of one large one, and says which cameras those
adjustments do not agree on. It runs an [image subset
adjustment](image-subset-adjustment.md) from the same start for each of
several seeds, each adjusting a different random subset of the images alone
and placing every other image against it; it brings the runs into one frame,
gives each image the median of the poses the runs placed it at, flags the
images the runs place far apart or that too few runs place at all, and
triangulates every point once from the consensus poses. One run from a small
subset can place part of a capture badly; the runs from other subsets rarely
place the same image badly in the same way, so where they disagree the image
is flagged rather than taken from one run. It is step 4's first part of the
subset pipeline of
[drafts/bundle-adjustment-scaling.md](../../drafts/bundle-adjustment-scaling.md#a-subset-of-the-images-first),
whose later steps adjust a subset made to include the flagged images and
polish the result with the passes over every image; the report says, for each
image, how many runs placed it, how far they spread and why it is flagged, so
that those steps and any other caller can tell a consensus that placed the
capture from one that did not.

## Rust API

The consensus lives in
[image_subset_consensus.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/image_subset_consensus.rs),
re-exported from `sfmtool_core::geometry`, and is bound as
`sfmtool.geometry.bundle_adjust_image_subset_consensus` by
[image_subset_consensus.rs](../../../crates/sfmtool-py/src/geometry/image_subset_consensus.rs).

```rust
pub const DEFAULT_FLAG_SPREAD_SIGMAS: f64 = 30.0;

pub struct ImageSubsetConsensusOptions {
    pub run: ImageSubsetAdjustmentOptions, // every run's (the run's defaults)
    pub seeds: Vec<u64>,                   // one run each, at least 2 ([0, 1, 2])
    pub flag_spread_sigmas: f64,           // the flag's bound, in the runs' σ (30)
}

pub enum ConsensusFlag {
    Unplaced,   // no aligned run placed it; it keeps its pose
    TooFewRuns, // fewer than two aligned runs placed it, or no more than half
    Spread,     // a majority placed it, spread over the bound
}

pub struct ConsensusImage {
    pub runs: usize,            // aligned runs that placed it
    pub spread_px: Option<f64>, // None where fewer than two did
    pub flag: Option<ConsensusFlag>, // None: the runs agree on it
}
// placed(), agreed() and by_majority() read them.

pub struct ImageSubsetConsensusRun {
    pub seed: u64,
    pub adjustment: ImageSubsetAdjustment,     // the run's own report
    pub quats: Vec<UnitQuaternion<f64>>,       // its poses, in its own frame
    pub trans: Vec<Vector3<f64>>,
    pub to_consensus: Option<Se3Transform>,    // its frame onto the consensus's
}

pub enum ImageSubsetConsensusEnd { Placed, NoRun, Cancelled }

pub struct ImageSubsetConsensus {
    pub runs: Vec<ImageSubsetConsensusRun>, // one per seed, in order
    pub reference_run: Option<usize>,       // the run whose frame is the consensus's
    pub sigma_px: Option<f64>,              // the runs' σ
    pub images: Vec<ConsensusImage>,        // one per image
    pub points: Vec<ImageSubsetPoint>,      // Triangulated or Kept
    pub point_at_infinity: Vec<bool>,
    pub residual_norms: Vec<f64>,           // every observation's, at the end
    pub inliers: usize,                     // within run.refinement.inlier_sigmas · σ
    pub end: ImageSubsetConsensusEnd,
}
// flagged(flag), agreed() and aligned_runs() count them.

pub enum ImageSubsetConsensusError {
    Run(ImageSubsetAdjustmentError), // what a run refuses
    TooFewSeeds { count: usize },
    SeedRepeated { seed: u64 },
    FlagSpread { value: f64 },       // not positive, or NaN
}

pub fn bundle_adjust_image_subset_consensus(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    image_frame: Option<&[u32]>, // n_img: each image's rig frame
    size: usize,                 // each run's subset, in images or rig frames
    options: &ImageSubsetConsensusOptions,
    progress: &Progress<'_>,
) -> Result<ImageSubsetConsensus, ImageSubsetConsensusError>;
```

**Why it takes the bundle adjuster's arrays.** The arguments are those of
[`bundle_adjust_image_subset`](image-subset-adjustment.md#rust-api), which
each run is, with the subset's size in place of the subset: every run starts
from the arrays as given and reads every image through the same intrinsics,
and the consensus needs each run's poses and points and nothing a
reconstruction adds. A caller holding a reconstruction gathers the arrays once
and writes back only the answer.

**Why every subset is random.** The call takes a size and not an
`ImageSubset`, because its runs have to come from different subsets. The
units of a [spread subset](image-subset-adjustment.md#the-spread-choice)
before its random fill are the same for every seed, so up to the capture's
saturation point the runs would be one run repeated, agreeing on every image
with nothing checked, and past it they would share those units and their
errors.

**Why each run's report is kept.** A caller deciding what to do with a flagged
image, or a measurement comparing the consensus with one run, needs what each
run did: its subset, its σ, how each other image's refinement ended and the
poses it reached. `runs` holds each run's report and poses as the run returned
them, with the similarity that takes them into the consensus frame.

**Why the report says plainly where it did not place the capture.** An early
solve is the case the pipeline has to serve, and on one the consensus can end
`Placed` with no image agreed: most images unplaced and every placed one
flagged
([measurements](image-subset-consensus-measurements.md#an-early-solve)).
`agreed()` and `flagged(Unplaced)` say so, and `NoRun` says that no subset
could be adjusted at all. `inliers` alone does not: images no run placed keep
the start's poses, whose observations can still be inliers.

A consensus of three runs of ten images:

```rust
use sfmtool_core::geometry::{
    bundle_adjust_image_subset_consensus, ConsensusFlag, ImageSubsetConsensusEnd,
    ImageSubsetConsensusOptions,
};
use sfmtool_core::progress::Progress;

let out = bundle_adjust_image_subset_consensus(
    &cameras, &mut quats, &mut trans, &mut points, &uv, &obs_img, &obs_pt,
    Some(&at_infinity), None, 10, &ImageSubsetConsensusOptions::default(),
    &Progress::none(),
)?;
assert_eq!(out.end, ImageSubsetConsensusEnd::Placed);
let disputed: Vec<usize> =
    (0..out.images.len()).filter(|&i| !out.images[i].agreed()).collect();
let unplaced = out.flagged(ConsensusFlag::Unplaced);
```

## The consensus

**1. The runs.** One run of `bundle_adjust_image_subset` per entry of
`options.seeds`, each with `ImageSubset::Random { size, seed }` at
`options.run`, from a copy of the arrays as given. They run in turn rather
than in parallel: each run's adjustment and refinement are already parallel
inside, the three phases of each nest inside one phase per run so that a
listener reads them in order, and running them together would hold a copy of
the state per run at once for no fewer linearized rows. A run **places** an
image where the image is in its subset and the passes classed it fitting, or
outside it and its refinement ended fitting, judged at the run's [placement
noise level](image-subset-adjustment.md#the-placement-noise-level). A stuck
image is not placed by that run: its refinement found a pose its observations
do not support ([why
not refine it at another σ](#the-σ-the-runs-refine-at)).

**2. One frame.** Each run's subset adjustment fixes no gauge, so the runs'
frames differ by a similarity. Of the runs that ended `Placed`, the one that
placed the most images, the smallest seed on a tie, is the **reference**, and
its frame is the consensus's; choosing it by those two rather than by the
order the runs ran keeps the result the same in any order. Each other run is
brought into its frame by a similarity fitted from the images both runs
placed, in two parts. The **rotation** comes from the cameras' orientations
alone: each image gives the rotation from the run's world to the reference's
that takes its one orientation to the other, and their chordal mean is taken
three times, the second and third over the 80% of the images nearest the mean
before it. The **scale and offset** then come from the centres at that
rotation, by the trimmed least-squares fit with the rotation given
([reconstruction-alignment.md](../analysis/reconstruction-alignment.md#the-fit-at-a-given-rotation)),
again three rounds keeping the best 80%, the rounds and share the camera mode
of `align_reconstructions` fits two reconstructions' cameras with.

The centres take no part in the rotation, because a run's centres can err by
more than its orientations do: a similarity fitted to the centres, or to the
centres with a point on each camera's axis, turns the whole run to fit the
centres' errors, and every image of the run is then misplaced by that turn
([the alignment measured](#the-alignment)). The orientations also fix the
rotation where the centres lie near one line, as a walking video's or a rig's
path does. A run that shares fewer than three placed images with the
reference, whose centres give no positive scale, or that did not end `Placed`,
is not aligned (`to_consensus` is `None`) and takes no part in what follows.

**3. The consensus pose** of an image some aligned run placed is, over those
runs, in the consensus frame:

- its **centre**, the per-axis median of their centres;
- its **rotation**, the per-component median of their world-to-camera
  rotations as unit quaternions, each first put on the hemisphere of the
  smallest seed's among them so that `q` and `-q` count as one rotation,
  normalized.

A median rather than a mean, because one run of three can place an image
degrees off while the other two agree within a hundredth of a degree, and the
per-axis median of three ignores the one; a per-axis median rather than the
geometric median or a medoid, because it has a closed form, is a function of
the set and not of its order, and comes from `sfmtool_core::numeric`. For
rotations within a few degrees of each other, the per-component median of
quaternions on one hemisphere is, to first order, the per-axis median of the
rotation vectors about any one of them. The image's pose is written from the
two, translation `-R·c`. An image no aligned run placed keeps its pose.

**4. The spread and the flag.** For each run that placed the image, the
**displacement** of its pose from the consensus pose is `f · (θ + ‖Δc‖ / d)`
pixels: `θ` the angle between the run's rotation and the consensus rotation,
`Δc` the offset between the two centres, `d` the median over the runs of each
run's median distance from the image to the finite points it placed that the
image observes, in the consensus frame's units, and `f` the geometric mean of
the image's two focal lengths through its own intrinsics. `f·θ` is how far a
rotation moves an observation near the principal point, and `f·‖Δc‖/d` how far
a centre offset at most moves one at the median distance; with no finite point
the second term is left out. The image's **spread** (`spread_px`) is the
median of the displacements over the runs that placed it, so that one run of
three placing it far off does not flag an image the other two agree on, as it
does not move the consensus pose. The flag is then, in this order:

- `Unplaced`: no aligned run placed it;
- `TooFewRuns`: fewer than two aligned runs placed it, or no more than half of
  them, so that its pose has no majority to check it against (with three
  runs, an image two placed is checked; one placed by one is not);
- `Spread`: its spread is over `flag_spread_sigmas · σ`, σ the median of the
  noise levels the aligned runs' subsets ended at (`sigma_px`).

The bound is in pixels per noise level, the same on an image of any size: an
image is flagged where its runs place its observations a median of more than
30 noise levels from the consensus. The units and the multiple were chosen by
measurement ([the threshold's units](#the-threshold)).

**5. The points.** Every point is triangulated from its observations in the
images a majority of the aligned runs placed (agreed, or flagged `Spread`), at
their consensus poses, by `retriangulate_points_at`, the re-triangulation the
single run triangulates its other points with
([image-subset-adjustment.md](image-subset-adjustment.md#rust-api)), each
point starting unplaced, with `run.free_points.cross` and
`run.passes.tracks.min_track`. A `Spread` image's pose is the median of a
majority and the best there is for it, and the polish that follows reads its
observations again; an image with no majority is left out, as the single run
leaves out the images its refinement did not place. A point with fewer than
two usable observations there keeps its row and representation as given and is
`Kept`.

**What is written.** The poses, rows and representations are written where the
call ends `Placed`; on `NoRun` and `Cancelled` nothing is. A kept point's row
is the one given, in the start's frame, which the reference run's frame
differs from by the drift of its gauge.

**Progress.** The runs share 90% of the range, a phase "run one seed's image
subset adjustment" each with the run's own phases inside, and the points take
10% under "triangulate from the consensus poses". A cancel is read before each
run, by each run, and before the triangulation; the call then ends `Cancelled`
with the runs that ran in `runs`.

## The choices measured

The measurements, on the four test-data ground truths, the 333-image walking
video, an early solve of a 143-image capture and two two-fisheye rig captures,
are in
[image-subset-consensus-measurements.md](image-subset-consensus-measurements.md).

A **badly placed** image is one whose consensus pose, in a frame that maps the
consensus onto the full adjustment's reference, displaces its observations by
more than 40 of the reference's noise levels, by the same `f · (θ + ‖Δc‖ /
d)`. Which images those are depends on the frame, so each count is given in
two: the **rotation frame**, fitted to the images' orientations and then their
centres, and the **centre frame**, the similarity fitted to their centres
([the setup](image-subset-consensus-measurements.md#the-setup)).

### The alignment

Four ways to bring a run into the reference's frame were compared. One
similarity fitted to each centre and a point on each camera's axis left 230
images badly placed in the rotation frame and 301 in the centre frame; the
rotation from the orientations first, and then the scale and offset from the
centres, leaves 172 and 199, and at the same bound flags 597 images where the
other flags 697. On the 80-image rig capture at 4 frames one run's centres
differ from the reference's by 3.1% to 3.7% of the extent at the median, which
turned that run by about 2° under the one similarity and put the consensus's
worst image 2.0° to 2.4° off; with the rotation first the worst is 0.89° to
0.91° off and no image is badly placed. A trim of rotations and centres
together, and an L1 fit in place of the trim, were no better
([measurements](image-subset-consensus-measurements.md#the-alignment-of-the-runs)).

The alignment does not help where the runs themselves place an image badly. On
the 62-image rig capture at 6 frames the same images stay 6.4° to 10° off at
the worst, placed by pairs of runs 1.6° to 14° apart or by one run, and are
flagged; and an early solve still has no agreed image.

### The threshold

Three units for the flag were compared at several multiples: the spread in
units of the runs' σ (the angle one noise level subtends at the focal length,
the unit chosen); the same in units of the reference's σ, which the call does
not have; and the spread over the median spread of the capture's images, a
unit with no noise level in it. The spread over its median found 70% of the
badly placed images at a multiple that flagged nearly as many images as the
bound built, since on a capture whose runs all disagree the median spread
rises with them. At 30 of the runs' σ the flag finds 168 of the 172 badly
placed images of the rotation frame and 187 of the 199 of the centre frame,
and about a quarter of the images it flags are badly placed; at 40 it misses 4
and 7 more, and at 60 19 and 26 more. The median of the runs' displacements
finds 1 and 5 fewer than the largest does and flags a fifth fewer images. No
pixel, degree or share of the extent is fixed: σ is measured by the runs, and
the displacement is in pixels of each image through its own focal length.

The flag does not find every badly placed image. The ones it misses are at the
smallest sizes: on the dino at 3 images, Kerry Park at 2 frames, the seoul
bull at 6 images and the walking video at 6
([measurements](image-subset-consensus-measurements.md#the-consensus)).

### The σ the runs refine at

A small subset's σ is up to 22 times below the capture's. The runs refine
the other images at it, and judge them at their placement noise level, σ
corrected for the short tracks that lower it. Two readings of the images left
stuck were compared, with the runs judging at σ: the consensus reads a stuck
image as not placed by that run (the one built), and the run refines its stuck
images again at a σ measured over the other images' residuals at the poses
they reached. The second places more
images, but that σ measures the other images' own errors against points the
subset placed loosely: up to 31 times the reference's σ at the small subsets
of the test data, and thousands of times from some subsets of the early solve,
at which the stuck test passes nearly any pose. With it, 1.8 times as many
images with a consensus pose are badly placed. `bundle_adjust_image_subset`
therefore refines at the subset's σ, and a stuck image is a run that did not
place it. The placement noise level is measured from the subset's own
residuals and does not read the other images'.

### Images few runs placed, and the seed count

A majority rule decides an image few runs placed: with three runs, an image
two placed has a consensus pose checked by its spread, and one placed by one
is flagged `TooFewRuns` with that run's pose. Adding seeds until the flagged
set stops changing was measured against a fixed count with five and seven
seeds: more seeds place more images, but the flagged set does not settle at
the sizes where images are flagged, since a new subset places images the
others did not, and the flag found 87% to 91% of the badly placed images where
at three seeds it found 98% in the rotation frame and 94% in the centre frame.
The count is fixed, three by default, as the draft measured; a caller can pass
more.

## Determinism

Each run gives the same result on any thread count
([image-subset-adjustment.md](image-subset-adjustment.md#determinism)). The
reference run is chosen by placed images and seed, the alignment is a function
of the two runs, the medians do not depend on the order of their values, and
the triangulation gives the same result on any thread count
([triangulation-rules.md](../reconstruction/triangulation-rules.md#determinism)),
so the consensus is the same, bit for bit, on one thread and on several, and
for the same seeds in any order. Other seeds give another consensus.

## Parameters

The defaults are `ImageSubsetConsensusOptions::default` in
[image_subset_consensus.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/image_subset_consensus.rs):
the run's defaults, seeds 0, 1 and 2, and `DEFAULT_FLAG_SPREAD_SIGMAS`, 30.
The subset's size has no default, as for one run.

## Python bindings

`sfmtool.geometry.bundle_adjust_image_subset_consensus(cameras, image_camera,
quaternions_wxyz, translations, points, uv, obs_image, obs_point, *,
subset_size, seeds=None, flag_spread_sigmas=30, image_frame=None,
point_at_infinity=None, image_adjustments=None,
image_radial_bspline_adjustments=None, image_rolling_shutter_rates=None,
rolling_shutter_scanlines=None, free_points_cross=True, max_iters=60,
min_obs=12, passes=None, refinement=None, progress=None)` takes the arrays and
the run's settings as `bundle_adjust_image_subset` does. It returns a dict of
the state, `quaternions_wxyz`, `translations`, `points` and
`point_at_infinity`; `runs`, one dict per seed of `seed`, its own
`quaternions_wxyz` and `translations`, `to_consensus` (an `Se3Transform` or
`None`) and the keys `bundle_adjust_image_subset` reports from `subset` to
`end`; `reference_run`; `sigma_px`; per image `image_runs`, `spread_px` (NaN
where fewer than two runs placed it) and `flags` (`None`, `"unplaced"`,
`"too_few_runs"` or `"spread"`); the points `triangulated` and `kept` as index
arrays; `residual_norms`, `inliers` and `end` (`"placed"` or `"no_run"`). No
argument is changed. Every `ImageSubsetConsensusError` is a `ValueError`, and
a cancelled `progress` raises `InterruptedError`.

```python
from sfmtool.geometry import bundle_adjust_image_subset_consensus

out = bundle_adjust_image_subset_consensus(
    cameras, image_camera, quaternions_wxyz, translations, points, uv,
    obs_image, obs_point, subset_size=10, point_at_infinity=point_at_infinity,
)
disputed = [i for i, f in enumerate(out["flags"]) if f is not None]
```

## Testing

[image_subset_consensus/tests.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/image_subset_consensus/tests.rs)
holds the four test-data ground truths, perturbed as the single run's tests
perturb them:

- **The poses come back, and what the runs dispute is flagged.** Three runs of
  10 images on the dino and seattle and of 16 on the seoul bull place every
  image, agree on at least 75, 18 and 15, with the median image under 0.02°,
  0.04° and 0.07° and the worst under 0.12°, and leave more than 70% of the
  observations within the inlier bound. On the seoul bull at 6 images, where
  one run places an image over 1° off, every image over 1° off is flagged and
  every agreed image is within 0.2°; a `Spread` flag reads a spread over the
  bound and an agreed image one under it from two runs or more.
- **A rig.** Kerry Park at 6 frames: each run's subset is six whole frames, and
  at least 45 of the 48 images are agreed,
  the median under 0.08° and the worst under 0.6°.
- **The consensus pose** of hand-made poses, given in every order of their
  seeds and with every choice of sign of their quaternions: the middle
  rotation, with the sign of the smallest seed's, the per-axis median centre
  and the median displacement.
- **The alignment** of a run whose frame is turned, moved and seven times the
  size of the reference's: the scale, the rotation, the poses and the
  distances to the points come back in the reference's frame. Centres moved by
  a tenth of the extent and four images turned by 20° do not change the
  rotation; two common images, and centres mirrored through a point, give no
  alignment.
- **The points** of the seoul bull at 5 images: a point with fewer than two
  observations in images a majority placed is kept as given. More than 80 of
  the 275 points have two only with the images flagged `TooFewRuns`, more than
  60 of those have one in an image a majority placed, and more than 50 points
  are triangulated.
- **Order and threads.** The seeds 0, 1, 2 on one thread and 2, 0, 1 on four
  give the same poses, points, residuals and report bit for bit; other seeds
  another consensus.
- **An image no run placed** keeps its pose and is `Unplaced`; with no
  spread bound, exactly the images one run or no majority placed are
  `TooFewRuns`.
- **No subset that can be adjusted**: every observation of its own point,
  every run degenerate, the call ends `NoRun` with nothing written.
- **Points at infinity** stay directions of unit norm with crossing off, with
  a median residual within 1.7 σ.
- **Cancellation and phases**: cancelled before the call no run runs;
  cancelled after the runs nothing is written; uncancelled, a phase per run
  and one for the points, in order.
- **Refusals**, each variant, with nothing written.

The Python binding is tested in
[test_image_subset_consensus_rust_bindings.py](../../../tests/rust_bindings/geometry/test_image_subset_consensus_rust_bindings.py).

## Non-goals

It does not adjust a subset made to include the flagged images, polish the
result with the passes over every image, or choose the subset's size; those
are the later parts of steps 4 and 5 of the [draft
pipeline](../../drafts/bundle-adjustment-scaling.md#the-pipeline). It cannot
see an error that every run shares, since the flag reads only the spread
between runs. It is not the tool for an early solve, on which its report shows
it placed little.