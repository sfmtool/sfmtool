# Expanding the views of every track

In a reconstruction that stores patches, each point carries a patch, a small
square centred on the point that stands for the piece of surface the
photographs show there, and a track, the list of images that observe the
point, each with a keypoint, the pixel where that image sees the patch's
centre. A solve builds a track from feature matches, so a track often leaves
out images that see the same piece of surface: the feature was not detected
there, or was not matched. Expanding a track's views finds those images and
adds an observation in each. `bench::expand_track_views` runs it over every
point of a reconstruction and returns a new reconstruction, with every point
at the index it had, and a report with one status per point. It adds
observations only: no observation a point has is removed or moved, and no
point, patch or camera moves.

For each point it does what the bench, the place in the viewer where a point's
track is held and judged before it is committed ([`bench.md`](bench.md)), does
when a person puts the point on it, runs *Geometry Search*, lets the
evaluation that follows judge what the search added, and presses *Commit*,
with every observation the point has kept. The search asks the
reconstruction's geometry which other images see the patch from its front and
show what the track's own views show, and adds each as a candidate
observation at the patch centre's projection. The evaluation scores each
candidate against the point's stored bitmap and takes in the ones that clear
the track's thresholds. The commit's record holds the point's observations and
the ones taken in.

The per-point steps are the bench's own, specified in
[`editable-track.md`](editable-track.md): `search_geometry` (§ "Searching by
geometry"), the evaluation (§ "Evaluating") and the commit. `sfmtool-ops`
defines the op Expand All Track Views over this function
([`../../ops.md`](../../ops.md)), and the op is what Python's
`sfmtool.bench.expand_track_views` ([Python binding](#python-binding)),
`sfm xform --expand-track-views`
([`expand-track-views-command.md`](../../cli/reconstruction/xform/expand-track-views-command.md)),
the viewer's `Expand All Track Views...` on a reconstruction row's menu and
the viewer's MCP tool `expand_all_track_views`
([`../../gui/edits/expand-all-track-views.md`](../../gui/edits/expand-all-track-views.md))
run. `sfm embed-patches` expands the views of a
patch cloud it builds, with the same view selection, before it localizes any
keypoint
([`../patch/patch-view-selection.md`](../patch/patch-view-selection.md)); this
function is the form for a reconstruction that already stores its patches.

## Rust API

The function, its options, its report and its error are in
[`bench/expand_track_views.rs`](../../../crates/sfmtool-core/src/bench/expand_track_views.rs)
and re-exported from `sfmtool_core::bench`.

```rust
/// The geometry as a source of views.
#[derive(Debug, Clone, PartialEq, Params)]
pub struct GeometryViewSourceOptions {
    /// Ask the geometry for views. `true` by default.
    pub enabled: bool,
    /// The fraction of a track's own self-agreement that an image's ZNCC to
    /// the track's reference appearance has to reach for the geometry to
    /// admit it. 0.7 by default, the default of
    /// `Thresholds::geometry_search_min_relative_zncc`.
    #[param(show_if = "enabled", range = 0.0..=1.0)]
    pub min_relative_zncc: f64,
}

/// One group of settings per source of views, each with its own switch.
#[derive(Debug, Clone, PartialEq, Default, Params)]
pub struct ExpandTrackViewsOptions {
    pub geometry: GeometryViewSourceOptions,
}

impl ExpandTrackViewsOptions {
    /// `NoSource` where every source is off, `BadMinRelativeZncc` where the
    /// geometry's bar is not a number in `0 ..= 1`.
    pub fn check(&self) -> Result<(), ExpandTrackViewsError>;
}

pub fn expand_track_views(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &ExpandTrackViewsOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, ExpandTrackViewsReport), ExpandTrackViewsError>;

#[derive(Values)]
pub struct ExpandTrackViewsReport {
    pub points: Vec<ExpandedTrack>, // one per point, in index order
    pub searched: usize,            // points the sources were asked about
    pub expanded: usize,            // points that gained an observation
    pub candidates: usize,          // candidate observations, over every point
    pub added: usize,               // observations added, over every point
    pub skipped: ExpandTrackViewsSkipCounts, // points skipped, by why
}

impl ExpandTrackViewsReport {
    pub fn of_points(points: Vec<ExpandedTrack>) -> Self; // the totals read off the statuses
    pub fn point(&self, index: u32) -> Option<&ExpandedTrack>;
}

#[derive(Values)]
pub struct ExpandedTrack {
    pub index: u32, // in the value the run worked on and the returned one alike
    pub outcome: ExpandTrackViewsOutcome,
}

#[derive(Values)]
pub enum ExpandTrackViewsOutcome {
    Searched {
        candidates: usize,      // images the sources admitted that the track did not observe
        added: usize,           // of them, the ones the evaluation took in
        added_images: Vec<u32>, // their images, ascending
    },
    Skipped { why: ExpandTrackViewsSkip },
}

#[derive(Values)]
pub enum ExpandTrackViewsSkip {
    NoObservations,
    NoPatchFrame,
    SearchRefused(String),     // the search's sentence
    EvaluationRefused(String), // the evaluation's sentence
    ObservationTurnedOut,
    NoBitmap,
    CommitRefused(String),     // the commit's sentence
}

#[derive(Values)]
pub struct ExpandTrackViewsSkipCounts {
    pub no_observations: usize,
    pub no_patch_frame: usize,
    pub search_refused: usize,
    pub evaluation_refused: usize,
    pub observation_turned_out: usize,
    pub no_bitmap: usize,
    pub commit_refused: usize,
}
impl ExpandTrackViewsSkipCounts { pub fn total(&self) -> usize; }

pub enum ExpandTrackViewsError {
    NoSource,
    BadMinRelativeZncc(f64),
    NoKeypoints,
    NoPatchFrames,
    NoPosedImage,
    ViewsMissing { got: usize, expected: usize },
    ImageOutOfRange { point: u32, image: u32, image_count: usize },
    Photograph(PhotographReadError),
    Cancelled,
}

// What the run refuses of the value without a photograph; the settings have
// `ExpandTrackViewsOptions::check`.
pub fn expand_track_views_preconditions(
    edited: &EditedReconstruction,
) -> Result<(), ExpandTrackViewsError>;
```

### Why it is shaped this way

- **The signature is the refit's.** A reconstruction in, a reconstruction and
  a report out, with the decoded photographs passed as one `ProjectedImage`
  per image and the region pool their reads reserve from, as
  [`refit_points`](refit-points.md) and [`refine_normals`](refine-normals.md)
  take them. Reading the photographs stays the caller's.
- **The options are one group per source of views.** A source is a way of
  finding images that may see a track's patch. The geometry is the one source:
  it asks the cameras and the photographs. Each source's group holds its
  switch, `enabled`, and its own settings beside it, so a second source is a
  second group and changes nothing in the first. With every source off there
  is nothing to ask, and the run is refused (`NoSource`) and not answered
  with a report of points that gained nothing.
- **The geometry's one setting is the bar the per-track search takes.**
  `min_relative_zncc` is written into each point's track as
  `Thresholds::geometry_search_min_relative_zncc`, the bar
  `search_geometry` reads, and has that bar's default. The search's other
  settings are `GeometrySearchOptions::default()`, which is what Track View's
  *Geometry Search* runs with.
- **The thresholds that judge a candidate are the bench's defaults.** A point
  that was never on the bench has no thresholds of its own, so its track gets
  the ones every track put on the bench starts with (`Thresholds::default()`),
  as the refit and the normal refinement give it. They are not options here.
- **The report carries its totals.** The per-point statuses are the record and
  the totals are sums over them, built by `of_points`. They are fields, not
  methods, because the report is the values of the op, and a surface that
  reads the values as JSON has no method to call.
- **A skip reason that wraps another step's refusal is that step's
  sentence.** The search, the evaluation and the commit each have an error
  type of their own with many variants; a status says which step refused the
  point and repeats its sentence, and the count of points per step is in
  `ExpandTrackViewsSkipCounts`.

### Example

```rust
use sfmtool_core::bench::{expand_track_views, ExpandTrackViewsOptions};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::progress::Progress;

let (next, report) = expand_track_views(
    &recon,
    &views,
    &RegionPool::for_kernel_call(),
    &ExpandTrackViewsOptions::default(),
    &Progress::none(),
)?;
println!(
    "{} observations added to {} of {} points, {} points skipped",
    report.added,
    report.expanded,
    report.searched,
    report.skipped.total(),
);
```

## What one point's expansion is

1. **The track.** `track_of_point` builds the point's track as the bench
   holds a point put on it: its patch frame, bitmap, keypoints and stored
   readings, every observation `in` and pinned, and the default thresholds.
   The geometry's bar is written into the thresholds.
2. **The search.** `search_geometry` runs from the point's reference
   observation, or from its first observation with a keypoint where the point
   names no reference. Every observation is `in`, so the reference appearance
   is fused from all of the track's images, each rendered at its own
   keypoint. The search projects the patch into every image, keeps the images
   that see it from its front with enough of it on the photograph, and admits
   each whose ZNCC to the reference appearance reaches the bar times the
   track's self-agreement. A track whose own views do not agree with one
   another (a self-agreement under view selection's trust gate) admits none.
   An admitted image the track does not observe becomes a candidate
   observation, `out` and not pinned, with the patch centre's projection as
   its keypoint. A point whose search admits no new image is done: its status
   is `Searched` with no candidates, and nothing is written for it.
3. **The evaluation.** `evaluate_rendering_bitmap`, the evaluation the viewer
   runs after every step, reads every observation's view of the patch, scores
   it against the point's stored bitmap and lets the thresholds decide each
   observation that is not pinned: a candidate that clears every bar is turned
   `in`, with one `in` observation per image. Where that changes which
   observations are `in`, the track is evaluated once more so that its
   readings are taken under the observations it ends with, as the viewer
   evaluates a track again after such a change; at most four evaluations run.
4. **The record.** `point_record` builds the record a commit writes from the
   observations that are `in`, in image order. The point's constraint is
   kept, as the normal refinement keeps it, since its centre has not moved.

**The point's own observations.** Each is pinned, so the evaluation does not
change its verdict, and no step here writes a keypoint, so each is written at
the keypoint it had. The one case in which an evaluation changes a pinned
observation is one it finds off its photograph, which it unpins and turns
`out`. A run removes no observation, so such a point is skipped
(`ObservationTurnedOut`) and keeps every column it had.

**The readings.** The record's readings and observation confidences are the
evaluation's, for the point's own observations as well as the added ones,
which is what a commit of the track writes. The stored bitmap is kept where
it names its reference observation. A bitmap that names none, as a point
whose reference is `-1` has, is rendered from the observation the
reference-view rule picks, and the record names that reference: this is what
every evaluation that renders the bitmap does with such a point
([`editable-track.md`](editable-track.md) § "Evaluating"). A point that
stores no reference observation and has no bitmap is written with the
reference the rule picks. The record's colour and `rms_reprojection_error`
are the ones every commit writes from its last evaluation, the colour read
at the bitmap's centre and the error over the longer track, and its normal
is written again from the patch frame.

A reconstruction with no readings column gains one where a grown point's
record brings a measured reading, by the rule of every point edit
([`../reconstruction/edited-reconstruction.md`](../reconstruction/edited-reconstruction.md)):
the column stands under the options the evaluation read the record under, the
grown points' rows hold their readings, and the rows of every point that did
not grow are "not measured". [`refit_points`](refit-points.md) adds the
column the same way. Where no point grows, no column is added.

### Points at infinity

A point at infinity (`w = 0`) is searched like any other, because the
per-track *Geometry Search* searches a direction patch: view selection
projects the patch as a direction, the evaluation reads it as a bearing, and
the record is written with `w = 0` and a zero normal, as a commit writes a
bearing. Nothing in the function divides by `w`.

### Points that are skipped

A skipped point keeps every column it had, and its status says why:

| `ExpandTrackViewsSkip` | When |
|---|---|
| `NoObservations` | the point has no observation, so there is no appearance to search with |
| `NoPatchFrame` | the point's stored half-vectors are zero, so it has no patch to project |
| `SearchRefused(sentence)` | `search_geometry` refused the track for another reason, such as an observation with no keypoint |
| `EvaluationRefused(sentence)` | the evaluation refused the grown track, such as one whose views would take more memory than `EvaluateOptions::max_cache_bytes` |
| `ObservationTurnedOut` | the evaluation turned out an observation the point already had |
| `NoBitmap` | the grown track has no bitmap to commit, in a reconstruction that stores one per point |
| `CommitRefused(sentence)` | the record was refused by `point_record` or by the point edit that writes it |

A read of a photograph that fails is not a skip: it stops the run, which
returns `ExpandTrackViewsError::Photograph` and writes nothing.

## Writing the answers

A grown track is longer than the stored one, so its record cannot be written
over the point's rows in place as the refit's is. Each record is applied as a
point edit, `EditedReconstruction::replace_point`, on an overlay over a copy
of the input, and the overlay is materialised once after the last point. A
materialisation puts a replaced point back at the index it replaced, and the
run deletes and adds no point, so every point keeps its index. A point that
gained no observation gets no edit. With no edit at all, the returned value is
the copy of the input.

The edit follows the rules of every point edit
([`../reconstruction/edited-reconstruction.md`](../reconstruction/edited-reconstruction.md)):
the record's observations are stored in image order, and in a reconstruction
that holds patch surfaces the point's surface rows are carried, with an added
observation given the default visibility row. After the materialisation, a
grown point that holds a measured patch surface has its bitmap and readings
rendered and read again through the surface
(`follow_measured_surfaces`), as the refit and the normal refinement do, so
its readings are the ones every writer with the photographs gives a measured
point.

The returned value is a copy for editing, so it carries no content hash of
the file the input was read from.

## The run

**Refusals.** Read before anything is copied: the options' check (`NoSource`,
`BadMinRelativeZncc`), then the refit's preconditions, in this function's own
error type: a reconstruction whose observations are `.sift` feature indexes
(`NoKeypoints`), one with no patch frames (`NoPatchFrames`), one with no posed
image, fewer views than images, and an observation that names an image the
reconstruction does not hold.

**Stages and progress.** `progress` reports two phases: `expand track views`,
which counts the points, and `write back`. The per-point steps run with a
progress that carries the cancel flag and reports nothing, since phases from
a parallel loop are not reported.

**Cancellation.** The flag is read before each stage, before each point and
inside the steps. A cancelled run returns `Cancelled` and writes nothing.

**Parallelism and determinism.** The points are expanded in parallel over the
rayon pool, in the bulk kernels' point order, each against the reconstruction
the run was handed. The records are applied after the loop, in index order,
so no point's search reads an observation the run added to another point,
and the answer is the same for any thread count.

**Cost.** A point's search renders its patch in every image that could see
it, so a run reads far more of the photographs than a refit does, which
renders each patch only in the images its track observes. The run time on the
checked-in reconstructions is not measured.

## Python binding

`sfmtool.bench.expand_track_views(recon, images, *, params=None,
progress=None)`, in
[`sfmtool-py bench/expand_track_views.rs`](../../../crates/sfmtool-py/src/bench/expand_track_views.rs),
runs the op Expand All Track Views on an `SfmrReconstruction` and returns
`(SfmrReconstruction, report)`. `images` is one decoded image per image of
the reconstruction, or an `ImagePyramidSet`.

- **`params`** is the op's params as a dict, `{"geometry": {"enabled": True,
  "min_relative_zncc": 0.7}}`, read by the params schema. A setting, a group
  or the whole argument left out is the default.
- **The report** is the op's values, `ExpandTrackViewsReport` as
  `Values::to_value` writes it, read into a dict: `points`, `searched`,
  `expanded`, `candidates`, `added` and `skipped`. A point's `outcome` is a
  dict with `kind` `"searched"` (and `candidates`, `added`, `added_images`)
  or `"skipped"` (and `why`, a dict whose `kind` is the reason).
- **Errors.** A setting the op does not take is a `ValueError` that names it
  by its path under `params`: an unknown key, a value of the wrong type or
  out of range, and every source off (`params.geometry.enabled`). They are
  raised before the photographs are read. A value with no JSON form is a
  `TypeError`. A refusal of the run as a whole is a `ValueError`, a
  photograph that could not be read a `RuntimeError`, and a run its
  `progress` cancelled an `InterruptedError`.
- **Progress.** `progress`, a `sfmtool.progress.Progress`, receives the two
  phases and the count of points. The run goes on a thread of its own with
  the GIL released while the calling thread runs Python's signal handlers
  every 50 ms, so Ctrl+C stops it
  ([`../../python-progress.md`](../../python-progress.md#cancellation-and-ctrlc)).

`parse_expand_track_views_text(text)` reads the params from the text form,
`geometry.min_relative_zncc=0.5`
([`../../params.md`](../../params.md#the-text-form)), with the same refusals,
and returns the dict with every setting.
`sfmtool.ops.op_help("expand_all_track_views")` gives the op's id, title and
doc and one entry per setting as the text form writes it.
`EXPAND_TRACK_VIEWS_OP` is the op's id, `"expand_all_track_views"`.

## Testing

[`bench/tests/expand_track_views.rs`](../../../crates/sfmtool-core/src/bench/tests/expand_track_views.rs)
runs on a synthetic textured plane seen by five pinholes, three in front of
which two observe the point, one behind the plane and a fifth in front. It
checks that the point gains an observation in each image in front that it
does not observe, at the patch centre's projection, and none in the image
behind; that its own keypoints, its position, its patch frame and its bitmap
are unchanged; that with the fifth camera's pose turned away from where its
photograph was taken, that image is not added, and that a second run adds
nothing; that at a bar of zero the geometry admits that image and the
evaluation leaves it out, so `candidates` is 2 and `added` is 1; that a
point with an observation whose keypoint is off its photograph, which the
evaluation turns out, is skipped as `ObservationTurnedOut` and keeps that
observation and every column it had; that in a
reconstruction of three points (one that grows, one that already observes the
third image, one with no patch frame) each status is at its point's index,
the totals are the sums of the statuses, the skip is counted under its
reason, the points that gained nothing are unchanged, the point that grew
keeps its ranged constraint, and the values fit the values schema; that a
bearing observed by three of four far cameras gains the fourth and is written
with `w = 0`; that every source off, a bar outside `0 ..= 1`, too few views
and a reconstruction without patch frames are refused; and that the run
reports its two stages and its count of points, and stops when cancelled
before it starts and part way.

The op's tests are in
[`sfmtool-ops/tests/expand_ops.rs`](../../../crates/sfmtool-ops/tests/expand_ops.rs)
([`../../ops.md`](../../ops.md#testing)).

[`tests/rust_bindings/bench/test_expand_track_views_rust_bindings.py`](../../../tests/rust_bindings/bench/test_expand_track_views_rust_bindings.py)
runs the binding on six points of the seoul_bull ground truth with one
observation taken out of three of the tracks. It checks that the run adds
observations, that each one the report lists is in the output and was not in
the input, and that at least one shortened track gains back its image; that
the report's totals are the sums of its statuses and the output's
observation count is the input's plus `added`; that no observation the input
had is gone or moved, no position moves and the input is unchanged; that the
geometry's bar reaches the search, with fewer candidates at a bar of 1 and
more at 0; that settings left out are the defaults; that a setting the op
does not take and every source off are refused by path, and a value with no
JSON form is a `TypeError`; that the settings are refused before the
photographs are read; that the progress receives the two phases and the
count of points, and a cancelled one stops the run; and the text form and
the help.

## Non-goals

- **No second source of views.** The geometry is the only source. A source
  that asks the reconstruction's SIFT index, as Track View's *Search
  Descriptors* does for one track, is not built.
- **No fit.** An added observation's keypoint is the patch centre's
  projection, and the point is not triangulated again. A caller that wants the
  added keypoints localized and the points solved with them runs
  [`refit_points`](refit-points.md) afterwards.
- **No subset of points.** The run takes every point; it has no list of
  point indexes.
- **No removal.** An observation the track's thresholds would turn out is not
  removed. Removing observations is Prune Covered Observations' and the
  bench's.
