# Image Subset Adjustment

An image subset adjustment places every camera and point of a reconstruction
by adjusting only a few of its images together: it chooses a small subset of
the images, runs a full bundle adjustment over the observations among them
alone, and then places every other image against the points that adjustment
placed, one image at a time with those points held, and every other point
from the images it then has. A small adjustment is cheap where a full one is
not, since its cost grows with the images and observations it solves over,
and the placement of each other image is a problem of six parameters solved
independently of every other. The result is near the minimum of a full
adjustment, not on it. It is an early-stage step for captures of hundreds to
tens of thousands of images, where one dense adjustment of the whole capture
costs too much. It is not a substitute for a full bundle adjustment: a
reconstruction that is already near its optimum it keeps about as it is
rather than improving it, and it has not been shown to remove large-scale
drift. It is one run of the subset pipeline of
[drafts/bundle-adjustment-scaling.md](../../drafts/bundle-adjustment-scaling.md#a-subset-of-the-images-first),
whose later steps run it from several random subsets, compare the runs to
find the images one subset places badly, and polish the result; the report
says, for each image and point, how this run placed it, so that those steps
and any other caller can tell a run that worked from one that broke.

## Rust API

The adjustment lives in
[image_subset.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/image_subset.rs),
re-exported from `sfmtool_core::geometry`, and is bound as
`sfmtool.geometry.bundle_adjust_image_subset` by
[image_subset_adjustment.rs](../../../crates/sfmtool-py/src/geometry/image_subset_adjustment.rs).

```rust
pub enum ImageSubset {
    Random { size: usize, seed: u64 }, // size images, or rig frames, at random
    Spread { size: usize },            // size of them, linked, that see the whole scene
    Images(Vec<u32>),                  // these images
}

pub struct ImageSubsetAdjustmentOptions {
    pub passes: AdjustmentPassesOptions,         // the subset's adjustment (the passes' defaults)
    pub refinement: ImagePoseRefinementOptions,  // the other images' (the refinement's defaults)
    pub free_points: FreePointPolicy,            // CROSS
}

pub enum ImageSubsetAdjustmentEnd {
    Placed,     // the three steps ran
    Degenerate, // the subset's adjustment measured no σ; nothing else ran
    Cancelled,
}

pub enum ImageSubsetPoint {
    Adjusted,     // placed by the subset's adjustment
    Triangulated, // placed after it, from the posed images
    Kept,         // placed by neither; its row is the one it had
}

pub struct ImageSubsetAdjustment {
    pub subset: Vec<usize>,                  // ascending
    pub weakly_linked: Option<Vec<u32>>,     // of a Spread choice, those not linked to the rest
    pub subset_classes: Vec<ImageClass>,     // parallel to subset, at the adjustment's end
    pub subset_observations: Vec<usize>,     // what the adjustment was given; passes index into it
    pub passes: Option<AdjustmentPasses>,    // None where cancelled before it
    pub sigma_px: Option<f64>,               // σ the adjustment ended at
    pub placement_sigma_px: Option<f64>,     // σ corrected for short tracks; judges `refined`
    pub refined: Vec<ImagePoseRefinement>,   // one per image outside the subset, ascending
    pub carried: Vec<usize>,                 // those whose pose is carried, or refined from that, ascending
    pub refined_from_carried: Vec<usize>,    // of those, the ones whose pose was refined from it
    pub points: Vec<ImageSubsetPoint>,       // one per point
    pub point_at_infinity: Vec<bool>,        // the representation each point ended with
    pub residual_norms: Vec<f64>,            // every observation's, at the end; +∞ where none
    pub inliers: usize,                      // within refinement.inlier_sigmas · σ, of every observation
    pub end: ImageSubsetAdjustmentEnd,
}
// adjusted(), triangulated(), kept() and refined_ending(end) count them.

pub enum ImageSubsetAdjustmentError {
    Input(BaInputError),                    // what bundle_adjust_solve refuses of the same arrays
    Passes(AdjustmentPassesError),          // a setting of options.passes
    Refinement(ImagePoseRefinementError),   // a setting of options.refinement
    ImageFrameLength { len: usize, num_images: usize },
    SubsetImageOutOfRange { entry: usize, image: u32, num_images: usize },
    SubsetImageRepeated { image: u32 },
    SubsetTooSmall { images: usize },       // fewer than 2 images
    StartPose { image: usize },             // a pose that is not finite
}

pub fn bundle_adjust_image_subset(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    image_frame: Option<&[u32]>, // n_img: each image's rig frame
    subset: &ImageSubset,
    options: &ImageSubsetAdjustmentOptions,
    progress: &Progress<'_>,
) -> Result<ImageSubsetAdjustment, ImageSubsetAdjustmentError>;

pub struct SpreadImageSubset {
    pub units: Vec<u32>,         // images, or rig frames, in the order chosen
    pub weakly_linked: Vec<u32>, // those that share too few points with the ones before
    pub images: Vec<usize>,      // the images of the units, ascending
}

pub enum SpreadImageSubsetError {
    Input(BaInputError),
    ImageFrameLength { len: usize, num_images: usize },
    StartPose { image: usize },
    Cancelled,
}

pub fn choose_spread_image_subset(
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    image_frame: Option<&[u32]>,
    size: usize,
    progress: &Progress<'_>,
) -> Result<SpreadImageSubset, SpreadImageSubsetError>;
```

The spread choice is in
[image_subset/spread.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/image_subset/spread.rs)
and is bound as `sfmtool.geometry.choose_spread_image_subset`.

**Why it takes the bundle adjuster's arrays.** The arguments are those of
[`bundle_adjust_in_passes`](bundle-adjustment.md#the-passes) and
[`refine_image_poses`](image-pose-refinement.md): the cameras as `BaCameras`,
with each image's intrinsic adjustment and each camera's rolling-shutter
scanlines, the poses, the points with their `point_at_infinity` mask and the
observation arrays. Each of its steps takes those arrays, so the call hands
each the same state without converting it, and every image is read through
the same intrinsics in all three. The reconstruction-level adjustment
([bundle-adjust.md](../reconstruction/bundle-adjust.md)) gathers these arrays
from a reconstruction, runs the passes on them and writes the answer back
into a new value, rescaling patch frames and placing the points that do not
fit; a run at that level would repeat the gathering and the write for each
subset. The draft pipeline's consensus runs several seeds from one start
and compares their poses and points, which needs each run's arrays and
nothing a reconstruction adds, so a run is a function of the arrays: a
caller holding a reconstruction gathers them once, copies them for each
seed, and writes back only the answer it keeps. No caller at the
reconstruction level runs it.

**Why the passes adjust the subset.** The subset's adjustment is
[`bundle_adjust_in_passes`](bundle-adjustment.md#the-passes) at its defaults
rather than one [plain solve](bundle-adjustment.md#the-plain-solve). The plain
solve reads its loss scale in a σ the caller states, and a caller starting
from poses that are off has no σ to state: its residuals measure how far the
start is off. The passes measure σ themselves, at the start and after each
solve, run the loss down from 40 to 8 σ as that σ falls, set the subset's
mismatches aside and classify its images, so the σ they end at is the noise
of the residuals at which the subset's points were placed, which is the σ the
refinement of the other images must read
([image-pose-refinement-measurements.md § Points away from the
reference](image-pose-refinement-measurements.md#points-away-from-the-reference):
read in another σ, images come back stuck). The plain solve is one pass of
them, so a solve over the subset that settles costs the passes three passes,
on a subset whose solves are small; the measurements
([image-subset-adjustment-measurements.md](image-subset-adjustment-measurements.md))
count that work beside a full adjustment's. Every intrinsic is held: a lens
released over a few images would be fitted to the part of the frame their
observations reach, where the passes over every image, run from the
result, release it over the whole frame.

**Why the triangulation is the reconstruction-level adjustment's.** The points
the subset did not place are triangulated by the re-triangulation the
reconstruction-level adjustment places its set-aside points with,
`retriangulate_points_at`, which runs the point estimation operation
([triangulation-rules.md](../reconstruction/triangulation-rules.md)) over the
observations in images classed fitting through each image's own intrinsics.
Its crossing between a position and a direction is the reconstruction-level
adjustment's: an observation that does not project costs
`INVALID_RESIDUAL`, where the passes' own re-triangulation caps that cost
at their mismatch bound. The two functions the draft names
do not fit: `triangulate_unplaced_points`
([growth-steps.md](growth-steps.md)) reads every image through one camera
with no intrinsic adjustment, so it cannot read a rig of two fisheyes or a
capture with per-image corrections, and `retriangulate_points`
([triangulation-rules.md § Retriangulating a
reconstruction](../reconstruction/triangulation-rules.md#retriangulating-a-reconstruction))
takes a reconstruction, which this call does not hold. All three end in the
same operation.

**Why a subset can be given.** `ImageSubset::Images` adjusts the images the
caller names, such as the draft pipeline's forced subset, made to include
the images the seeds disagree on; a test or a measurement names a subset to
compare one run with another. The frame column is read for the choice only by
the random and the spread one: a caller naming images names whole frames if it
wants them. A frame's images are [carried](#the-carried-poses) together however
the subset was chosen.

**Why there is a spread choice, and why it takes no seed.** A small random
subset can leave a part of the scene seen by none of its images, or by images
on one side only, or hold images that share too few points to be adjusted
together. `ImageSubset::Spread` picks images that [see every part from several
directions and share the points that hold them
together](#the-spread-choice). The same rule picks every image of the subset,
however large, and nothing in it is random, so there is nothing for a seed to
order. `weakly_linked` names the units that share too few points with the rest
of the subset, so a caller that finds it not empty knows that the capture has
parts the subset does not hold to each other.

**Why the spread choice is also a function.** A caller that sizes its subset
by what the choice finds, such as the units that can be taken before the first
weakly linked one, needs it before it runs an adjustment.
`choose_spread_image_subset` reads the arrays without the cameras or pixels,
which the choice does not use. It returns the units in the order chosen, whose
front is the choice at every smaller size. The adjustment runs the same code
on its start, so `ImageSubset::Images(choice.images)` is the same run. The cell
count, the direction grid and the observations a sighting needs are counts
that hold for a capture of any scale and image size, and the points a link
needs follow from the passes' defaults. They are not settings: no caller has a
reason to set them.

**Why the report holds what it does.** The draft pipeline's consensus needs, for
each run, the poses and points it reached, which images were in the subset,
which points the subset placed and which were triangulated after it, and how
each image outside the subset ended; a caller judging one run needs the same
and a single number for the whole: the share of every observation within the
inlier bound at the end, which falls where the subset placed part of the
capture wrong, as the draft's early-stage runs that broke show
([Where it does not work](../../drafts/bundle-adjustment-scaling.md#where-it-does-not-work)).
`residual_norms` are every observation's, so a caller can test any of them
again. `carried` and `refined_from_carried` tell a caller three kinds of image
apart: one in neither has the pose its first refinement reached, one in both has
a pose its own observations were fitted at from the place its neighbours gave
it, and may have ended fitting there, and one in `carried` alone has a pose that
none of its observations was fitted at. An entry of `refined` is the report of
the refinement that reached the returned pose; for an image in `carried` alone
there is none, and it is the first refinement's. Where no image of the subset
ended fitting, `carried` is empty, and the images not fitting have the pose they
were given, though their entries are the first refinement's too.

A run from a random subset of ten images:

```rust
use sfmtool_core::geometry::{
    bundle_adjust_image_subset, ImageSubset, ImageSubsetAdjustmentEnd,
    ImageSubsetAdjustmentOptions,
};
use sfmtool_core::progress::Progress;

let out = bundle_adjust_image_subset(
    &cameras, &mut quats, &mut trans, &mut points, &uv, &obs_img, &obs_pt,
    Some(&at_infinity), None, &ImageSubset::Random { size: 10, seed: 0 },
    &ImageSubsetAdjustmentOptions::default(), &Progress::none(),
)?;
assert_eq!(out.end, ImageSubsetAdjustmentEnd::Placed);
// The images whose pose is their neighbours' motion and nothing of their own.
let by_neighbours_only = out
    .carried
    .iter()
    .filter(|i| !out.refined_from_carried.contains(i));
```

A subset of at most 300 images, ending before the first image that shares too
few points with those before it:

```rust
let every = choose_spread_image_subset(
    &quats, &trans, &points, &obs_img, &obs_pt, Some(&at_infinity), None,
    quats.len(), &Progress::none(),
)?;
let linked = every.units.iter().take_while(|unit| !every.weakly_linked.contains(unit));
let subset = ImageSubset::Spread { size: linked.take(300).count() };
```

## The run

**1. The subset.** `ImageSubset::Random` orders the units, the images or,
with `image_frame`, the distinct rig frames, by a key that SplitMix64 mixes
from the seed and the unit's index, the generator and mixing
`PointOrder::Random` orders points by
([point-subset.md](../reconstruction/point-subset.md)), and takes the first
`size`; on a rig every image of a chosen frame is in the subset. A `size` at
or over the number of units takes every one, and the call is then the
passes over every image with no image outside the subset. `ImageSubset::Spread`
chooses units of the same kinds by [the spread choice](#the-spread-choice),
from the poses, points and observations the call was given. A subset, chosen
or given, of fewer than two images is refused (`SubsetTooSmall`), since no
point can be placed from one image.

**2. The subset's adjustment.** The passes are given the observations in the
subset's images of the points that two or more of the subset's images
observe, and every pose and point row, so that what those observations do
not reach is not moved: an image outside the subset has no observation in
them, and the solve passes it through unchanged, as it does any image no
observation touches. A point the subset sees once is not given to them,
since a single ray leaves its depth free. Every release is off. A point is
**adjusted** where it has an observation among those given, the passes'
last decisions include it, its row is finite at their end, and they ended
with a σ. σ is the last pass's, read at its solve's residuals.

**3. The rest.** Every image outside the subset is refined by
`refine_image_poses` at `options.refinement` and that σ, against the
adjusted points, held, every other row read as unplaced, and judged fitting
or stuck at the [placement noise level](#the-placement-noise-level) σ′. An
image with fewer than `min_observations` observations of adjusted finite
points is reported `Unconstrained`. Every image that did not end `Fitting` is
then [carried](#the-carried-poses): its pose becomes the one it was given, moved
as the subset's adjustment moved the images of the subset nearest it. It is
refined again from there, as before, and is given the pose one of the two
refinements reached where [its observations support that pose
more](#which-pose-an-image-is-given). Then every
point that is not adjusted
is triangulated from its observations in the **posed images**: the subset's
images the passes left fitting and the other images whose refinement, the first
or the second, ended `Fitting`. A stuck, unconstrained or unconverged image's pose is not one to
place a point by, as the passes' own re-triangulation does not read one.
Each such point starts the triangulation unplaced, so that the row it came
with, placed at poses that have since moved, is not weighed against the new
one; a point left with fewer than two usable observations keeps its row and
is reported `Kept`. With `free_points.cross` a point may cross between a
position and a direction, the change needing the passes'
`tracks.min_track` observations, as the passes' re-triangulation reads it.

**What is written.** The steps run on copies of the poses and points, which
are written back when the call returns `Ok`: a refusal from a step, which
the checks before the first rule out, leaves the arrays as they were. The
representation each point ends with is in `point_at_infinity`.

**An early solve.** A solve still being built has images with no
observations and images with a few, and a random subset can hold them or
leave them out. An image in the subset with too few observations is classed
unconstrained by the passes; one outside it with too few observations of
the adjusted points is reported `Unconstrained` by the refinement and is
carried; and a subset whose images share too few points for a solve ends
`Degenerate` with every image and point outside it as it was given. None of
them fails the call, and `inliers` over every observation says how much of
the capture the run placed. On an early solve of a 143-image capture one run
does not place the capture at any size measured: most of the other images
have too few observations of the subset's points, are reported
`Unconstrained` and are carried, and most points are kept
([image-subset-adjustment-measurements.md](image-subset-adjustment-measurements.md#one-run)).

**The σ the other images are refined at** is the subset's: it sets the
refinement's loss scales and its set-aside bounds. It is smaller than the
capture's, by up to a factor of 22 at the smallest subsets measured, since
the subset's points are fitted to few observations each. The passes over
every image, run from the result, measure σ again over every observation.

**Progress.** The call takes 60% of the range for the subset's adjustment,
under the phase "adjust the image subset", 25% for the refinement under
"place the other images", 5% for the second one under "refine the carried
images", a phase that opens only where there are such images, and 10% for the
triangulation under "triangulate the other points"; inside each phase the step
reports its own phases. A
spread choice comes before them under "choose the image subset", with 2% of
the range; a cancel during it ends the call with an empty `subset`. A
cancel is read before the adjustment, by the adjustment and the refinement
as their own specs say, and after each step; the triangulation does not read
one. A cancel ends the call `Cancelled` with the state its steps reached,
running no later step.

## The carried poses

The refinement of an image outside the subset can end three ways other than
fitting. A `Stuck` image has a pose that fewer than half of its observations
agree with; a `NotConverged` one has whatever pose its last solve stopped at;
an `Unconstrained` one was not refined and has the pose it was given, in the
frame the subset had before its adjustment moved it. None of the three is a pose
to return unchecked. A failed refinement can end anywhere, over 100° from the image's
place and far outside the scene, and a pose from before the adjustment does not
belong with the poses after it.

Each such image is therefore **carried**: it gets the pose it was given, moved
by the motion the subset's adjustment gave the subset's images nearest it, or
[a refined pose near that one](#which-pose-an-image-is-given) where its
observations support it more. A
start that is wrong mainly as a whole, by a drift that grows along the capture,
has about the same error in images that are near each other, and that error is
what the nearest images' motion removes. The part of an image's error that its
neighbours do not share stays.

**The neighbours** of an image are the 7 images of the subset, classed fitting
by the passes, whose centres were nearest its own before the adjustment, the
smaller index first at equal distances. A subset with fewer fitting images gives
all it has. An image of the subset that is not classed fitting carries no other,
since its own motion is not to be trusted, and an image outside the subset does
not either: at a pose the refinement calls fitting it can still be wrong, and
on a large capture carrying by such images too leaves some over 5° off that the
subset's own do not
([measurements](image-subset-adjustment-measurements.md#the-carried-poses)).

**The motion.** For a neighbour `j` with rotation `R₀`, centre `c₀` before and
`R₁`, `c₁` after, `M = R₁ᵀ·R₀` is how the adjustment turned the world as `j` saw
it, and a point `x` that moved rigidly with `j` goes to
`c₁ + s·M·(x − c₀)`. The scale `s` is one number for the call: that of the
similarity between the two states, fitted by rotation first and then by centres
over the images that ended fitting in and outside the subset, each fit repeated
over the 80% of the images it agrees with most, as the
[consensus](image-subset-consensus.md) aligns two runs. The image's centre
goes to the per-axis median of the places its neighbours give it, and its
rotation is multiplied by the inverse of the per-component median of their
turns, taken as unit quaternions on one hemisphere and normalized. The medians
leave out up to three neighbours that moved otherwise. Where the
neighbours all moved by one similarity, the image moves by exactly that one.

**A rig frame** is moved as one. With `image_frame` given, the neighbours are
those nearest the mean of the frame's centres, that mean goes where they
take it, and every image of the frame that is carried turns about it by the one
turn, its offset scaled by `s`. Two images of a frame that both keep the carried
pose keep the pose they had relative to each other. An image of the frame that
ended fitting, or that is given a refined pose, has that pose, since the
refinement places each image on its own, and does not place the others by the
rig.

**When there is little to carry by.** With one neighbour the image moves
rigidly with it. Where no positive scale maps the centres, as with a single
fitting image, `s` is 1. Where no image of the subset ended fitting there is no
motion: the images have the pose they were given, and `carried` is empty.

**A cancel** never leaves a carried pose that the report does not name. The
poses are chosen, below, once the second refinement has ended, and only then
written. A call cancelled before that returns the poses of the first refinement
with `carried` empty, and one cancelled after it, during the triangulation,
returns the poses chosen with `carried` and `refined_from_carried` naming them.

**Why these choices.** Leaving the given pose untouched is simpler, but the
median image is then 1.2 and 1.4 times as far off on two draws of a drift over a
12,310-image capture, where neither leaves an image over 5° off, and the median
stuck image 1.4 times on the four test-data captures, where 223 stuck images are
over 5° off in place of 175. The count of neighbours changes little from 5 to 15
([measurements](image-subset-adjustment-measurements.md#the-rules-for-carrying-compared)).

### Which pose an image is given

A carried pose is never far from the image's place unless the start was, but it
keeps the part of the image's error that its neighbours do not share. A failed
refinement often ends near the image's place, nearer than the carried pose, and
sometimes ends nowhere near it. The image's own observations tell the two apart
in part, and the run's other images in part, so both are read.

An image that was refined and did not end fitting has three poses: the one the
**first** refinement reached from the pose given, the **carried** one, and the
one a **second** refinement, with the same settings and against the same
points, reaches from the carried one. For each, the observations of adjusted
points within `inlier_sigmas · σ′` are counted, the count the placement test
reads. The image is given the refined pose with the larger count, the first
at equal counts, if

- that count is larger than the carried pose's, and
- the pose is **within reach** of the carried one: the angle between them and
  the distance between their centres are each at most 4 times the median, over
  the images of the run that ended fitting, of the same measure between the pose
  an image ended at and the one the subset's images carry it to, that image and
  its own rig frame left out of its neighbours.

Else it is given the carried pose. An `Unconstrained` image was not refined, has
fewer than `min_observations` observations to count, and keeps the carried pose.
So does every image where no fitting image has a neighbour outside its own frame
to measure the reach by.

**Why a reach.** The count alone is not enough. On the large capture a pose can
be over 5° off and still agree with dozens of the image's observations, where
the carried pose agrees with fewer: by the count alone 357 of 2,285 images are
over 5° off there, where the carried poses leave none. The
reach says how far from its carried pose an image of this run is found when it
is placed well, whatever the start's error was, and so needs no angle or
distance of its own. It is read over every fitting image and not over the
subset's alone, which can lie much nearer their carried poses than the others
do: a subset adjusted before the call hardly moves in it. It is a multiple of
the median, which leaves more images within 1° than the 95% quantile does, 6,214
in place of 5,932 on the test-data captures, with 26 more over 5° there and none
more on the large capture. The factor is tuned on the runs the measurements
report, with none held out: it is the largest whole one that lets no such
pose through on the large capture, where 2 to 4 let through none and 5 lets
through four ([measurements](image-subset-adjustment-measurements.md#the-reach)).

**Why no margin.** A pose has six degrees of freedom, which three observations
fix, so a refined pose agrees with about three observations whether it is right
or not. Requiring it to lead the carried pose by more than one or three of them
keeps up to 25 more of the 9,139 images within 5° and loses up to 112 within 1°
from the starts 2° off, and the passes run from the result then leave more
images over 1°, so a lead of one is enough. The two refinements nearly always
reach the same pose when their counts are equal; deciding between them by the
robust cost instead changes none of the figures measured.

**What it gives up.** Few of these images come to fit: 260 of 6,271 on the
test-data captures, nearly all on the dino, and none on the large one. Most of
the refined poses given are of images still classed stuck, and no point is
triangulated from them. With few
observations the count is weak evidence: on seattle, whose stuck images have
19 observations of adjusted points at the median, the median centre of a stuck
image is 0.4% of the extent off where the first refinement's is 0.3%, though
its median rotation is no further off and fewer images are far off. Three other
figures are worse than with the first refinement's poses: the images within 1°
from the solve files, 286 in place of 291, and on one of the two draws of the
large capture, 248 in place of 259, and the images over 1° after the passes run
from seattle's results, 122 in place of 109. In each of them fewer images are
over 5° off
([measurements](image-subset-adjustment-measurements.md#the-carried-poses)). A
pose in `carried` is a start for a later adjustment and not a placement, unless its
entry in `refined` ends fitting.

**The motion is the call's own.** It is read from the poses the subset's images
are given and the ones they end at. A caller that has already adjusted the
subset and gives the call those poses beside the other images' old ones leaves
no motion to carry by, and the carried poses are then about the ones given.

## The spread choice

The spread choice takes images one at a time, each time the one that adds the
most views of the parts of the scene that need them, among the images that
share enough points with those already taken. It reads the start's poses,
points and observations and nothing else: no pixel and no image name. The
images' order decides nothing but a tie.

**Cells.** The scene's parts are **cells** of its finite points that have an
observation. The points are cut in two halves of equal count, each half again,
and so on eight times, to at most 256 cells; a cell of 8 points or fewer is not
cut. Each cut is across the axis on which the cell's points range the
furthest between their 10% and 90% quantiles, so a few far points do not decide
it. Halving the count puts the cells where the points are, whatever the
capture's scale: a small object that holds half of the points has half of the
cells.

**Directions.** An observation sees its point's cell along the ray from its
image's centre to the point. The ray's direction falls in one of 54 bins, a
3×3 grid on each face of a cube, about 30° across each.

**Points at infinity** have a direction and no position. A direction is seen
along the same ray from every image, so there is no second side to see it
from: the points at infinity in one direction bin are one cell, apart from the
finite cells, whose every view is from the same direction. A capture of points
at infinity alone is chosen to see every direction; no unit of it is linked,
since a direction holds no centre, so every unit after the first is reported as
weakly linked.

**What a unit sees.** A unit, an image or a rig frame, sees a cell from a
direction where it has 3 observations or more there, a frame's counted over
its images together. An observation whose point has a row that is not finite,
or lies on the image's centre, is of no cell and direction, and counts only as
one of its unit's observations.

**The link of a unit** counts the equations its points give between its pose
and those of the units already chosen. A finite point that one chosen unit
sees gives 1: its two rays must meet, which is one condition. One that two or
more see gives 2: its place is known from them, and the unit's observation of
it has two components. A unit's point is counted once, however many of its
images see it. A point at infinity counts nothing, since it does not hold a
centre, as the refinement and the passes' image classes count only
observations of finite points.

**The link a unit needs** is 48. It follows from two of the passes' defaults
([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)): a
solve is run on no fewer than 12 observations (`min_obs`), 24 equations, and
an image is classed fitting with up to half of its observations wrong
(`stuck_fraction`), so a unit with twice 24 equations still has 24 when half of
them are wrong. That is 24 points that two chosen units see, or 48 that one
does. The code computes it from the default values of those two settings. A
call given other values of them still needs a link of 48, so that the choice is
the one `choose_spread_image_subset`, which takes no pass settings, makes.

**The gain of a unit** is a sum over its sightings, the pairs of a cell and a
direction it sees. With `v` the chosen units that see the cell from any
direction, and `b` those that see it from this one, a sighting counts

| `v` | 0 | 1 or 2 | 3 or more |
|---|---|---|---|
| `b = 0` | 3/4 | 1 | 2/`v` |

divided by `4b` where `b` is 1 or more. A cell that one or two chosen units see
counts more than one that none does, because the adjustment takes nothing from
a point only one of its images sees: the second view places the cell's points
and the third is the first that checks the depth those two give them. Later
views count less with each one, and a view from a direction the cell is already
seen from counts at most a quarter, since its rays are nearly parallel to
those of the unit before. No gain reaches zero, so the rule has something to
choose by at any size: once every cell has three views the choice goes on to
give the least seen cells more. The weights matter little beside the link: in
a sweep of eight sets of them the badly placed images changed by less than a
third
([measurements](image-subset-adjustment-measurements.md#the-link-and-the-gains)).

**The order.** The first unit is the one with the largest gain. Each later step
takes the unit with the largest gain among those whose link is 48 or more. Of
units with equal gains the one with more observations is taken, and of those
the one with the smaller index.

**When no unit is linked.** Where no unit left has a link of 48, the step takes
the one with the largest link, by its gain on a tie, and reports it in
`weakly_linked`. If some unit shares any point with the chosen ones, that keeps
the subset as well held together as the capture allows; if none does, every
link is 0, and the step starts a separate component from the unit with the
largest gain. Later steps go back to the rule above as soon as a unit is
linked. The first unit has none before it and is not reported.

**What it gives up.** Images that share few points with the others are taken
late or not at all, so a spread subset can leave more of them unplaced than a
random one that happens to hold them. On the backyard capture, whose last eight
images have 27 to 42 observations each, a spread subset of 16 images leaves 22.5
of the 26 fitting against 25.9 with a random one, though none of its fitting
images is badly placed. Those images end `Unconstrained` or `Stuck` and are
[carried](#the-carried-poses), and their points are `Kept`, so the report names
them. At very small sizes many fitting images are still badly placed, 6.2 per run at 2 frames
of the rig capture, with either kind of subset
([measurements](image-subset-adjustment-measurements.md#the-spread-choice)).

**The gains are whole numbers.** A sighting that counts 1 is held as the
integer 720720 · 2^20, and the others as whole parts of it, so that a sum does
not depend on the order of its terms and two gains that are equal compare
equal; in floating point the last bits would decide such ties, and ties are
common.

**Gains and links are kept exact by updating them.** A gain can rise as well as
fall, since a second view of a cell counts more than a first, so a gain
computed at an earlier step is no bound on the gain now, and a heap of old gains
would take the wrong unit. Taking a unit changes only the views of the cells it
sees and of its points. Two inverted lists, the sightings of each cell and the
units of each point, give the units those changes reach, and each step adds the
differences to their gains and links. A point changes links only at its first
and second view, so all the links together cost at most two passes over the
observations, however many units are taken. The numbers of terms changed are
reported on `progress` as the values `gain_updates` and `link_updates`.

## The placement noise level

An image outside the subset took no part in placing the points, so its
residuals hold the whole noise of its observations, where the subset's own
residuals hold less: a point moves to fit the observations it is placed
from, and takes up part of their noise. Judged at the subset's σ, an image at
its right pose is then called stuck. The **placement noise level** σ′
(`placement_sigma_px`) is the noise the subset's residuals show once that
part is given back, and the inlier counts and the test of fitting or stuck of
every image outside the subset are read at `inlier_sigmas · σ′`.

**The degrees of freedom.** Let every residual component have standard
deviation `σ` before the points are fitted. A position observed `k` times in
the subset's last solve is fitted by 3 parameters to `2k` components, so its
residuals keep `d = 2k − 3` degrees of freedom, and the expected sum of their
squares is `d·σ²`, not `2k·σ²`: each residual is smaller than the noise by
`√(d/2k) = √(1 − 3/(2k))` in root mean square, one half at `k = 2`, 0.71 at 3
and 0.90 at 8. A point at infinity has 2 parameters, so `d = 2k − 2` and the
factor is `√(1 − 1/k)`. A point with `d ≤ 0` fits its observations exactly
and says nothing of the noise.

**The median.** σ is not a root mean square: it is the median residual norm
over `√(2 ln 2)` ≈ 1.1774, the median norm of an isotropic two-dimensional
Gaussian ([bundle-adjustment.md](bundle-adjustment.md)). Each residual is
therefore divided by the median norm `m` expected of it at `σ = 1`:

- with `d ≥ 2`, `m = 1.1774·√(d/2k)`, the residual read as isotropic. A
  simulation of points seen from 3 cameras puts the median 2% to 6% under
  that and of 4 cameras 1% to 2% under it, by how the cameras are spread,
  since the noise a position takes up is not the same in every direction;
- with `d = 1`, a position seen twice, `m = 0.6745·√(1/2) = 0.477`. The two
  rays can fail to meet in one way only, so each residual lies along one line,
  and its size is that of a one-dimensional Gaussian, whose median is 0.6745
  of its spread. This is 0.405 of 1.1774, not one half.

σ′ is the median of `‖r‖ / m` over the residuals σ is read from: those of the
last solve's observations, in images left fitting. Every group of residuals
has its median at `σ` after the division, so the median of all of them is `σ`
whatever the mix of track lengths. σ′ is never under σ, as no `m` is over
1.1774, so an image that fits at σ fits at σ′.

**What it does not count.** The poses of the subset's images take up noise
too, 6 parameters per image, which matters only where an image has few
observations. The points' own errors add to the residuals of an image that
did not help to place them, most where the image sees a point from a side
the subset does not. Both leave σ′ under the size of the residuals of a
rightly placed image, so the test stays on the strict side.

**Why it judges and does not refine.** The pose an image reaches depends on
σ and not on σ′, so the two rules differ only in which images the report
calls fitting, and so in which images the other points are triangulated
from. Refining at a wider noise level was measured in the consensus and
gives more badly placed images
([image-subset-consensus-measurements.md](image-subset-consensus-measurements.md#the-σ-the-runs-refine-at)).

**No count of observations is asked beyond `min_observations`.** An image
judged from few observations is wrongly called fitting more often than one
judged from many, but no bound on the count, on the share of the image's
observations that are of adjusted points, or on the displacement its pose's
covariance predicts was found that follows from what a pose needs and leaves
the rightly placed images in
([measurements](image-subset-adjustment-measurements.md#the-evidence-an-image-is-placed-from)).
The report gives each image's `observations_of_finite_points` and
`inliers_after`, which a caller can test.

**At a small subset, fitting is weak evidence of a right pose.** The subset is
loosely held there and its points are off by more than the noise, so σ′
admits badly placed images with the rightly placed ones. Over the runs
measured at 3 and 6 images and at 2 and 3 rig frames, 2,702 images are fitting
at σ′ and 1,867 at σ, and 598 and 271 of them are badly placed, further than 40
of the full adjustment's σ from where it puts them; at 10 and 16 images and 6
and 10 frames, 17 of 4,122 and 15 of 4,040 are
([measurements](image-subset-adjustment-measurements.md#the-placement-noise-level)).

## Determinism

A random subset is a function of the seed and the unit indexes, and a spread
one of the start's poses, points and observations. The passes, the refinement and the
triangulation each give the same result for every thread count
([bundle-adjustment.md](bundle-adjustment.md#testing-requirements),
[image-pose-refinement.md](image-pose-refinement.md#determinism-and-precision),
[triangulation-rules.md](../reconstruction/triangulation-rules.md#determinism)),
so the run's poses, points and report are the same, bit for bit, on one thread
and on several. Two seeds give two independent runs from the same start; a
spread subset has no seed, and gives one run.

## Parameters

The defaults are `ImageSubsetAdjustmentOptions::default` in
[image_subset.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/image_subset.rs):
the passes' measured defaults
([bundle-adjustment.md § The passes](bundle-adjustment.md#the-passes)), the
refinement's ([image-pose-refinement.md § Parameters](image-pose-refinement.md#parameters)),
and `FreePointPolicy::CROSS`. The refinement's `inlier_sigmas` is also the
bound of `inliers`. The subset's size has no default: the smallest useful
size ranged from 2 to 35 images on the draft's captures and did not follow
the image count, so the caller states it.

## Python bindings

`sfmtool.geometry.bundle_adjust_image_subset(cameras, image_camera,
quaternions_wxyz, translations, points, uv, obs_image, obs_point, *,
subset_size=None, spread_subset_size=None, seed=0, subset=None,
image_frame=None, point_at_infinity=None, image_adjustments=None,
image_radial_bspline_adjustments=None, image_rolling_shutter_rates=None,
rolling_shutter_scanlines=None, free_points_cross=True, max_iters=60,
min_obs=12, passes=None, refinement=None, progress=None)` takes the arrays as
`bundle_adjust_solve` does, exactly one of `subset_size` (a random subset, of
`seed`, which the others do not read),
`spread_subset_size` (a spread one) and `subset` (a `uint32` array), and the
settings as two dicts, `passes` keyed as `bundle_adjust_in_passes`' keyword
arguments and `refinement` as `refine_image_poses`'. It returns a dict of the
state, `quaternions_wxyz`, `translations`, `points` and `point_at_infinity`;
`subset`, `weakly_linked` (an index array, `None` but for a spread subset),
`subset_classes` and `subset_observations`; `passes`, a dict of the passes' `end`, `passes`,
`consensus_start` and `inclusion` as `bundle_adjust_in_passes` returns them;
`sigma_px` and `placement_sigma_px`; `refined`, as `refine_image_poses` returns
it; `carried` (an index array), the images whose pose is
[carried](#the-carried-poses) or was refined from the carried one, and
`refined_from_carried` (an index array), the latter; the points `adjusted`,
`triangulated` and `kept` as index arrays;
`residual_norms`, `inliers` and `end` (`"placed"` or `"degenerate"`). No
argument is changed. Every `ImageSubsetAdjustmentError` is a `ValueError`, and
a cancelled `progress` raises `InterruptedError`.

```python
import numpy as np
from sfmtool.geometry import bundle_adjust_image_subset

out = bundle_adjust_image_subset(
    cameras, image_camera, quaternions_wxyz, translations, points, uv,
    obs_image, obs_point, subset_size=10, seed=0,
    point_at_infinity=point_at_infinity,
)
share = out["inliers"] / len(obs_image)
```

`sfmtool.geometry.choose_spread_image_subset(quaternions_wxyz, translations,
points, obs_image, obs_point, *, size, image_frame=None,
point_at_infinity=None, progress=None)` returns a dict of the index arrays
`units`, `weakly_linked` and `images`. A `SpreadImageSubsetError` is a
`ValueError`, but for a cancelled `progress`, which raises `InterruptedError`.

## Testing

[image_subset/tests.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/image_subset/tests.rs)
holds the four test-data ground truths, perturbs every pose by 0.2° and 0.5%
of the extent of the camera centres, and compares each run's poses with the
ground truth's in the frame that best maps the poses of the images the run
left fitting, since the subset's adjustment fixes no gauge:

- **One run brings the poses back.** From a random subset of 10 images the
  images left fitting number at least 13 of the seoul bull's 17, 75 of the
  dino's 85 and 24 of seattle's 26, with their median rotation under 0.15°,
  0.025° and 0.05°, their worst under 0.25°, 0.1° and 0.12°, and their median
  centre under 0.3%, 0.01% and 0.06% of the extent, against a start whose
  median image is 0.18° to 0.2° and 0.5% off; more than 70% of every
  observation ends within the inlier bound. The bounds are one and a half
  to two and a half times what was measured.
- **Images a short-track subset's σ would refuse.** On the dino from its own
  poses, a random subset of 10 images leaves at least 63 of the other 75
  fitting, at least 12 of which have under half of their observations within
  the inlier bound at σ, and each of those is within 0.1° of its place.
- **The placement noise level.** On seattle with directions added, its pixels
  its own projections with 0.5 px of noise and every point the subset adjusts
  seen by two of its images, σ is under 0.35 px and σ′ within 15% of
  0.5 px. A track that fits its point exactly gives no noise level.
- **A rig's frames are chosen together.** On Kerry Park's 24 frames of two
  fisheyes a subset of 6 frames is 12 images, both of each chosen frame and
  none of any other; at least 45 of the 48 images end fitting, the median
  under 0.1° and 0.2% of the extent and the worst under 0.8°. A size past the
  units takes every image.
- **Points at infinity.** Seattle with 20 directions added per image, each
  seen by that image and the next: with crossing off every direction stays a
  direction of unit norm and the median residual of their observations is
  within 5 σ; with it on, some cross to far positions and most do not.
- **An explicit subset** is the one adjusted, ascending; the adjustment is
  given exactly the observations of points that two of its images see, and
  a random run's subset, named, repeats that run bit for bit.
- **A spread subset** is the one `choose_spread_image_subset` gives from the
  start, adjusted as the same images named are, bit for bit, in a phase before
  the others; a cancel during the choice moves nothing.
- **A spread subset of three images** of the seoul bull is adjusted from each of
  twelve perturbed starts: its images share at least the 48 points the smallest
  linked subset does, and every run ends `Placed`.
- **Determinism.** One thread and four give the same poses, points, residuals
  and ends bit for bit; another seed chooses another subset.
- **An early solve's images, and a subset that cannot be adjusted.** With
  one subset image given no observation and one other image three, the first
  is classed unconstrained and keeps its pose, the second is reported
  `Unconstrained` and is carried, and the rest are placed about as well as with
  the two whole;
  two images that share no point end `Degenerate` with every array as it
  was; a subset of one image, given or chosen, is refused.
- **Images refined again.** On the dino from a start 2° off, image by image, with
  a subset of three, at least seven images outside it come to fit only from
  their carried poses, all within 0.25° of their places; each image in
  `refined_from_carried` is in `carried` and its entry is the second
  refinement's; and no image in `carried` is over 6° off.
- **Carried images.** On seattle with one image outside the subset given three
  in four of its keypoints in the reverse order and another three observations, the first ends
  `Stuck` and the second `Unconstrained`; `carried` holds every image that did
  not end fitting; their poses are those the subset's fitting images carry them
  to, which a subset image that is not fitting would have changed; and they are
  within 0.5° and 1.5% of the extent of their places.
- **Cancellation and phases.** Cancelled before the call, nothing moves;
  cancelled as the other images' placement opens, only the subset's images
  have moved, no point is triangulated and every other image is reported
  cancelled; uncancelled, the four phases open in order.
- **A cancel among the carried poses.** On the dino from a start 2° off, image by
  image, where the whole run carries at least five images: cancelled as the
  second refinement opens, no image is reported carried, no image has the
  carried run's pose for it, and each refined image's observations agree with
  its returned pose in the number its entry gives; cancelled as the
  triangulation opens, the poses and both lists are the whole run's.
- **An image that keeps the first refinement's pose.** On the dino from its own
  poses, at least one image that does not end fitting is not in `carried`, and
  for each such image, and each in `refined_from_carried`, the observations
  within the bound at the returned pose are as many as its entry's
  `inliers_after`.
- **Refusals**, each variant, with nothing written.

[spread/tests.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/image_subset/spread/tests.rs)
tests the spread choice alone:

- **The gain of a sighting**: a cell one or two units see counts the most, one
  none sees less, later views less again, and the same direction less than
  another.
- **The link**: on a scene laid out by hand, the unit of the largest gain is
  passed over while it shares too few points and taken once it shares enough,
  a unit no link reaches is taken last and is reported, and a point seen by two
  chosen units counts twice what one seen by one does.
- **The chosen set is linked**: on the four captures, every unit of a small
  choice shares at least the points the link asks for with the units before it,
  counted again from the observations.
- **Rig frames** see with their images' observations together and are taken
  whole.
- **Points at infinity** are seen from one direction from every place, and add
  to an image that sees finite points too.
- **Degenerate scenes**: no image, a size of 0 and one past the units, images
  with no observation, rows that are not finite, a point on its image's centre
  and equal positions.
- **The 54 bins** are all reached, each under 60° across.
- **The updates**: on the dino, on Kerry Park's frames and on seattle with
  directions added, the order is the one found by computing every gain and link
  from the observations at every step.
- **Refusals**, each variant, and a cancel.

[carry/tests.rs](../../../crates/sfmtool-core/src/geometry/bundle_adjust/image_subset/carry/tests.rs)
tests the carrying alone, on cameras laid out by hand:

- **The nearest neighbours' motion**, a turn, a shift and a scale, is applied
  exactly, with two of the seven and every image further away moving otherwise.
- **A rig frame** carried whole keeps the relative pose of its images, which
  come apart where they are carried as two images, and one image of a frame is
  carried as it is with the other.
- **One neighbour, none, and no positive scale.**
- **The reach** is four times the median angle and distance between the images'
  poses and the ones the anchors carry them to, with an image's own rig frame
  left out, and there is none without an anchor of another frame.
- **The choice** of an image's pose: the larger count, equal counts, none larger
  than the carried pose's, a pose too far in angle or in distance, an image that
  was not refined, and no reach.

The Python bindings are tested in
[test_image_subset_adjustment_rust_bindings.py](../../../tests/rust_bindings/geometry/test_image_subset_adjustment_rust_bindings.py).
How close one run comes to a full adjustment, and the work each does, are
measured in
[image-subset-adjustment-measurements.md](image-subset-adjustment-measurements.md).

## Non-goals

It runs one subset. Running several seeds, taking their consensus and
flagging the images whose poses spread between the seeds is
[image-subset-consensus.md](image-subset-consensus.md); adjusting a subset
made to include the flagged images is proposed in step 8 of
[drafts/bundle-adjustment-scaling.md § Steps](../../drafts/bundle-adjustment-scaling.md#steps).
It does not release an intrinsic, resect an image from no pose, or reach the
minimum of a full adjustment; the passes over every image from its result
do.
