# Patch cover

A reconstruction finds thousands of points, and where each carries a patch, a
small oriented square of surface measured from the photographs that see it, one
surface is described many times over by patches that know nothing of each other.
A **patch cover** describes the same scene with few patches, each as large as
the photographs agree on one surface: `bench::build_patch_cover` takes a
reconstruction whose points have patches and builds a new one with the same
cameras and images whose points are the cover's patches. It shows the shape of a
solve at a glance, and gives later steps one measured surface where there were
many.

On the solve of `dino_dog_toy`'s 85 photographs that is checked in, 260 patches
cover 39% of the photographs' area, where the 6,626 patches of its own points
cover 26%
([`patch-cover-measurements.md`](patch-cover-measurements.md)).

A point of the cover is a **cover patch**. It is an ordinary point with a
measured patch surface
([`../../formats/sfmr-file-format.md`](../../formats/sfmr-file-format.md)),
and nothing marks it as one. The result holds no point of the input and names no
parent for its patches.

## Rust API

The function, its options, its report and its error are in
[`bench/patch_cover.rs`](../../../crates/sfmtool-core/src/bench/patch_cover.rs),
re-exported from `sfmtool_core::bench`, and bound as
`sfmtool.bench.build_patch_cover` (§ "Python binding"). The op Build Patch Cover
([`../../ops.md`](../../ops.md#the-ops)) runs it on a reconstruction and puts the
cover in its place, in SfM Explorer
([`../../gui/edits/build-patch-cover.md`](../../gui/edits/build-patch-cover.md)),
over MCP and as `sfmtool.ops.build_patch_cover`. Its parts are in
[`patch_cover/`](../../../crates/sfmtool-core/src/bench/patch_cover): `starts`
chooses where patches begin, `grow` grows one, `matching` compares two
photographs through a surface, `texels` holds the rules over a patch's texels,
`raster` keeps what is covered, and `queue` orders the starts.

```rust
#[derive(Params)]
pub struct PatchCoverOptions {
    pub min_texel_px: f64,
    pub max_measuring_views: usize,
    pub min_zncc: f64,
    pub min_kept_share: f64,
    pub min_observations: usize,
    pub min_new_share: f64,
    pub recentre: bool,
    pub stop_share: f64,
    pub stop_starts: usize,
}

impl Default for PatchCoverOptions { /* § "Parameters" */ }

impl PatchCoverOptions {
    pub fn check(&self) -> Result<(), PatchCoverError>;
}

// The refusals that need no photograph, for a value with its pending edits.
pub fn build_patch_cover_preconditions(
    edited: &EditedReconstruction,
) -> Result<(), PatchCoverError>;

pub fn build_patch_cover(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &PatchCoverOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, PatchCoverReport), PatchCoverError>;

#[derive(Values)]
pub struct PatchCoverReport {
    pub points_at_infinity: usize,
    pub unusable_points: usize, // no patch, or fewer than two posed images
    pub candidates: usize,
    pub patches: usize,         // the result's points
    pub measured_starts: usize,
    pub outcomes: StartOutcomeCounts, // one count per variant of StartOutcome
    pub cover_share: f64,             // of the posed photographs' area
    pub stop: PatchCoverStop,         // NoStartLeft or LittleAdded
    pub starts: Vec<CoverStart>,      // in the order they were taken
}

impl PatchCoverReport {
    // The report of `starts`, with their counts read off them.
    pub fn of_starts(starts: Vec<CoverStart>, cover_share: f64, stop: PatchCoverStop) -> Self;
    // The starts whose patch is in the result, in the order of its points.
    pub fn kept(&self) -> impl Iterator<Item = &CoverStart>;
    // points_at_infinity + unusable_points + candidates
    pub fn input_points(&self) -> usize;
}

pub struct CoverStart {
    pub source_point: u32,     // the input's point
    pub sizes: Vec<SizeTried>, // half_extent, side_px and SizeOutcome of each
    pub kept_share: Option<f64>,
    pub new_cover_share: f64,
    pub outcome: StartOutcome,
}

pub enum StartOutcome {
    Kept { point: u32 },
    Covered,
    NothingMeasured,
    LittleKept,
    FewObservations { observations: usize },
    LittleNew,
}

pub enum SizeOutcome {
    Passed,
    FewPhotographs,
    NothingMeasured,
    PhotographsDisagree,
}

pub enum PatchCoverError {
    NoKeypoints,
    NoPatchFrames,
    NoPosedImage,
    ViewsMissing { got: usize, expected: usize },
    ImageOutOfRange { point: u32, image: u32, image_count: usize },
    BadColumns(String), // a column of the value does not match its points or tracks
    BadOption { name: &'static str, value: f64, expected: &'static str },
    Photograph(PhotographReadError),
    Cancelled,
}
```

### Why it is shaped this way

- **A reconstruction in, another out**, as
  [`fill_surface_gaps`](fill-surface-gaps.md) has it. The cover replaces every
  point, so it is a value of its own beside the input and not an edit of it.
- **The report lists every start.** Which points gave nothing, and at which
  size, is what a reader needs to tell a scene with little texture from a
  setting that is too strict. `kept()` is in the order of the result's points,
  so a patch's history is found by its index. The counts of the starts are fields,
  since a surface that reads the report as a run's values may be given the length
  of the list alone.
- **The whole-run refusals are the refit's**
  ([`refit-points.md`](refit-points.md)), read before any photograph is, and so
  is whether the value's columns match its points and observations
  (`BadColumns`), which only Rust code that writes them directly can break. A
  reconstruction with patches and no usable point is no refusal: its cover is a
  reconstruction with no points.
- **The thresholds inside the rules over texels are constants.** They were
  chosen together on the measured scenes, and each means little without the
  others. The options are the settings whose effect a caller can state: how
  small a patch may be, how strictly photographs must agree, how much of a
  patch has to be kept and new, and when to stop.

### Example

```rust
use sfmtool_core::bench::{build_patch_cover, PatchCoverOptions};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::progress::Progress;

let (cover, report) = build_patch_cover(
    &recon,
    &views,
    &RegionPool::for_kernel_call(),
    &PatchCoverOptions::default(),
    &Progress::none(),
)?;
println!("{} patches cover {:.0}%", cover.point_count(), 100.0 * report.cover_share);
```

## Theory

### Where patches start

A patch starts from a finite point of the input that has a patch and that two
or more posed images observe. A point at infinity is a direction and lies on no
surface; it is counted and is not in the result.

Starts are taken in the order of what they would newly cover. A start's own
square is doubled up to twice while the points inside it lie near one plane,
which guesses the size it reaches, and its gain is the area of that square in
the photographs of the points around it that no patch covers yet. The guess
orders the starts and decides nothing else.

A start whose square at its first size is at least `1 − min_new_share` covered
is not measured (`Covered`). A start that is measured and gives no patch settles
the points near it too: those within half the half-extent of its largest size
that passed, or of its own patch where none did.

The run ends when no start is left, or when `stop_starts` measured starts in a
row together cover less than `stop_share` of the photographs. Near the end of a
run the sum over 40 starts is often close to that share, so a small change of
the input or of the order of the starts can move the end by many starts: on one
solve the cover was between 40.5% and 45.1% when only the number of starts
measured at the same time changed
([`patch-cover-measurements.md`](patch-cover-measurements.md) § "The batch
size"). The same input and options always end at the same start. With
`stop_share` at 0 the run ends only when no start is left.

### How a patch grows

1. **The group.** The points within three of the start's half-extents are its
   group. The plane that most of them lie on, within half a half-extent, gives
   the square's first normal. A solve whose patches face the mean viewing
   direction has normals about 40 degrees off the surface, and its points say
   the tilt better. The centre is where the ray through the start's keypoint in
   the **reference photograph**, the one of its track that faces the plane most
   directly, meets the plane.
2. **The photographs.** Each photograph of a track inside the square is matched
   against the reference through the square, which gives it a keypoint, or
   leaves it out where the best match scores under `min_zncc`. This matters for
   short tracks: several often lie on one place, each seen by other photographs,
   and together they hold most of the photographs a search would find. Once,
   the centre is triangulated along the reference's ray from the keypoints.
3. **The photographs kept back.** A third of the photographs, two to four, or
   one of three, are kept out of the measurement and judge it. They are drawn
   at random with a fixed seed.
4. **The measurement.** The masked-plane normal step
   ([`masked-plane-normal.md`](masked-plane-normal.md)), at its defaults,
   measures the square's normal and its height field at 24 × 24 texels from at
   most `max_measuring_views` of the other photographs, the ones most spread in
   angle.
5. **The judgement.** Each photograph kept back is compared with the reference
   through the measured surface, texel by texel. The first size passes when 30%
   of the judged texels agree. A larger size is compared with the last that
   passed: its share of agreeing texels may be 0.1 lower on the area both have,
   and 0.2 lower on the area it adds.
6. **The next size** is twice as large, and starts from the measured normal. The
   first that fails after one that passed is followed by one of 1.41 times the
   last that passed, and then the patch stops.

The first size is the start's own, doubled until a texel is `min_texel_px`
photograph pixels wide.

**The photographs kept back decide the size**, and not the step's own surface.
The step keeps nearly the whole square at every size, because its heights follow
a second surface where the photographs agree on one. So a cover patch can lie on
two objects that meet, such as a toy and the table under it, as long as its
heights are right. No rule looks for the edge between objects, and none rejects
uneven ground or foliage, where a patch gives the rough shape.

### What is kept of it

A texel is kept where at least three of the photographs kept back judge it, or
all of them where there are fewer, and 60% of those agree, and the step measured
a height there. Texels too few judge take the answer of those around them. Of
what is left, the connected part about the centre is the patch, with its holes
filled but for texels the photographs disagree on. A patch that keeps under
`min_kept_share` of its square is dropped (`LittleKept`).

Every photograph of a track on the kept surface is then compared with the
reference, and observes the patch when at least half of the kept texels it
judges agree and it shows at least 30% of them. Its visibility bits are the
texels that agree with their neighbours and that no point of the input lies in
front of. The reference shows every kept texel. A patch fewer than
`min_observations` photographs show is dropped (`FewObservations`).

### The move at the end

A match lets each photograph's keypoint move a little, so a whole patch can sit
at a wrong depth with every photograph agreeing: the keypoints moved along with
it. With `recentre`, the patch is moved to where its final keypoints
triangulate, when their rays are more than 4 degrees apart and the place is
within its half-extent. The heights go with it, and the keypoints stay.

On four solves this raised the share of cover patches whose surface lies where
independent points say from 58 to 90%, from 52 to 69%, from 86 to 94% and from
86 to 97%
([`patch-cover-measurements.md`](patch-cover-measurements.md) § "The move at the
end").

### What is new

What a patch covers is counted in cells of 4 × 4 photograph pixels: those, in
each photograph that observes it, whose centre lies on a texel the photograph
shows. A patch is kept when at least `min_new_share` of its cells are covered by
no patch before it (`LittleNew` otherwise).

### What the result holds

The image set is the input's, unchanged: the cameras, the poses, the per-image
adjustments and rolling shutter, the rig, the annotations and the colour model.
The point set is new:

| Column | In the cover |
|---|---|
| position, normal, patch frame | the centre, the normal and the sides of the measured square, which its heights are measured from |
| colour, bitmap (24 × 24) | rendered from the reference photograph |
| patch surface (24 × 24) | always, every point `measured`, with the visibility bits of each observation |
| `rms_reprojection_error` | the root mean square distance of its keypoints from where its centre projects |
| keypoints, reference observation | always |
| observation readings | where the input has them, under the input's options: each observation is read on its own render through the cover patch, and no row is the input's. A row has nothing measured where the options are not ones the crate reads under |
| `normal_confidence` | where the input has it, 255 for every point, since each normal is measured |
| point constraints | none. A constraint holds an input point, and no input point is in the cover |
| observation confidence | none. It rates an input observation, and the cover's are others |
| parent indexes, view-direction terms, display-only marks | none |

### Parameters

| Option | Default | Where it comes from |
|---|---|---|
| `min_texel_px` | 1.5 | with 24 texels, a smallest patch of 36 photograph pixels a side. Squares that started at 24 pixels stopped growing early: a very small square matches nearly everywhere, so any growth lowers its share. The windows and the search reach that have to hold a number of pixels are multiples of it |
| `max_measuring_views` | 12 | the step's time grows with the photographs; with at most 12 spread ones the covers of the measured solves are as good as with all of them, in less time |
| `min_zncc` | 0.6 | a score that windows on one surface reach and windows on two rarely do. Not fitted to a measurement of its own |
| `min_kept_share` | 0.39 | a patch kept in less of its square would have been better placed by another start. Not fitted to a measurement of its own |
| `min_observations` | 3 | two photographs agree at any depth along their epipolar line |
| `min_new_share` | 0.3 | lower values keep more patches that lie on one another. Not fitted to a measurement of its own |
| `recentre` | `true` | § "The move at the end" |
| `stop_share`, `stop_starts` | 0.005, 40 | past it, a start adds on average about a hundredth of a percent of the photographs |

A size in photograph pixels appears only where pixels are the evidence: a window
needs a number of them to tell a match from chance. The windows that judge a
size are 14 texels of the smallest patch, 21 pixels; those of the final
observations are 13/120 of the square's side, so that they say the same of a
patch at every size. A keypoint is sought within two such texels, 3 pixels, plus
a tenth of the square's side before a size has passed, and a twenty-fifth after.

## Python binding

`sfmtool.bench.build_patch_cover(recon, images, *, min_texel_px=None,
max_measuring_views=None, min_zncc=None, min_kept_share=None,
min_observations=None, min_new_share=None, recentre=None, stop_share=None,
stop_starts=None, progress=None)`
([`bench/patch_cover.rs`](../../../crates/sfmtool-py/src/bench/patch_cover.rs))
takes `images` as `sfmtool.bench.fill_surface_gaps` does, one decoded image per
image or an `ImagePyramidSet`. Each keyword is the option of the same name,
`None` for the Rust default.

It returns `(SfmrReconstruction, report)`, the report a dict:
`points_at_infinity`, `unusable_points`, `candidates`, `patches`,
`measured_starts`, `cover_share`, `stop` (`"no_start_left"` or
`"little_added"`), `outcomes` (how many starts ended in each way) and `starts`,
a list of dicts with `source_point`, `outcome`, `kept_share`,
`new_cover_share` and `sizes`, a list of dicts with `half_extent`, `side_px` and
`outcome`. A kept start adds `point`, and one with few observations
`observations`.

```python
from sfmtool.bench import build_patch_cover
from sfmtool.patches import ImagePyramidSet

cover, report = build_patch_cover(recon, ImagePyramidSet.read(recon))
cover.save("cover.sfmr")
```

A refusal raises `ValueError` with its sentence, and a cancelled `progress`
`InterruptedError`.

## Implementation notes

- **The bench's localizer does not do the matching.** It gives one score for a
  view and searches within a fixed number of samples; growing needs a score for
  each texel, through a surface no reconstruction holds yet, and a reach that is
  a share of the square. `matching` does both from the crate's projection
  through a height field (`WarpMap::from_patch_texel_heights`), photograph reads
  (`read_source_rect`), greys and sample between pixels.
- **The photographs a size is measured from are chosen by the step's own rule**
  (`choose_views`), which takes a first view and then each time the one farthest
  in angle from those taken. The step's first is the view nearest the mean
  viewing direction; the cover's is the reference photograph.
- **The centre is triangulated by `triangulate_track`**, which has no weights,
  so an observation whose ray misses by over three times the median is set aside
  and the rest triangulated again.
- **The step reads a start from a reconstruction of one point**, built from an
  empty copy of the input, and its visibility bits are not used, so its colour
  test, which decides only those, is off.
- **The bitmaps and colours are the render's.** The patches are written without
  them and then rendered together from their reference photographs by
  `render_and_read_again`, as every other edit that writes patches does, so they
  are RGB and follow the patch surface.

## Determinism and precision

The result and the report are the same for every thread count. Starts are
measured 16 at a time in parallel, each reading only the input and the
photographs, and the patches of a batch are taken in the order their starts were
chosen, each checked again against what the ones before it cover. A batch is
chosen before its patches are known, so a start whose guessed square the
starts chosen before it would mostly cover waits for a later batch. The batch
size is a constant because the result depends on it: it does not follow the
machine.

Greys, samples and scores are `f32`, since a photograph has 8 bits. The running
sums of a texel's windows are `f64`: a window's sum is the difference of sums
over the whole grid, and its variance the difference of two sums of squares.

## Testing

[`bench/tests/patch_cover.rs`](../../../crates/sfmtool-core/src/bench/tests/patch_cover.rs)
covers a textured plane seen by six cameras: where the patches lie and what they
record, the order of red, green and blue, where a patch ends, the move at the
end, one thread against many, each way a start can end and its count, the stop rule, the limit
on the photographs measured from, a point that hides a patch, the image set and
the columns of the result, points at infinity, an empty cover, the refusals, the
stages and cancellation. The rules over texels and the scores have tests
beside them.
[`test_patch_cover_rust_bindings.py`](../../../tests/rust_bindings/bench/test_patch_cover_rust_bindings.py)
covers the binding on a few points of the seoul_bull ground truth.
