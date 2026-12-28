# Picking Images from a Video

A video of a walk around a scene has many more frames than a
Structure-from-Motion solve should use. Neighbouring frames are nearly the same
picture and some frames are blurred. Picking images looks at a capture before
it is solved and chooses the frames a solve should use: frames spaced so that
the image moves by about a tenth of its width from one to the next, but never
so far apart that two consecutive chosen frames keep fewer mutual matches than
a floor, sharper ones in place of frames blurred against their neighbours,
and more frames where the capture is hard to follow. With the camera of a
sequence, given or found by a focal vote on the first frames it chooses (the
pilot vote), it also takes shorter steps where the steps it has chosen show
a near foreground in front of a distant view (the local density term). It
walks each sequence
from its first frame, measuring each step rather than taking a stride fixed
in advance. A capture whose neighbouring frames already match with fewer
matches than the floor, such as one subsampled from a video or a set of
photographs taken one after another, keeps every frame.
It makes no judgement of whether a capture can be solved: whether the frames
it chooses describe one camera motion through a static scene, and whether the
camera moved enough, is for the solve to find out. The geometry it fits is
the essential matrix of each step it has chosen, for the local density term,
which reads only how the parallax of the step's matches is spread, and the
pilot vote's focal, which sets only the camera that term measures with.

Everything is measured from SIFT features. The motion between two frames is
the median displacement of the features that match between them, and how well
they match is how many mutual matches they have
([frame-pair-matching.md](frame-pair-matching.md)); a frame's sharpness
and gradient structure tensor come from its `.sift` file's metadata
([sift-file-format.md § The reading image](../../formats/sift-file-format.md#the-reading-image)).
The walk reads only the frames it needs: the frames it chooses, the frames it
tries on the way and the frames around each frame it chooses. A source makes each frame's `.sift` files
exist: the extracting source extracts them on a pool of workers that runs
ahead of the walk, on the frames the walk predicts it will read, so a frame
gets a `.sift` file when the walk reads it or predicts it. The walk decides
only from frames it waited for, so the work done ahead changes how long a run
takes and never what it chooses. The [`sfm pick-images`](../../cli/image-feature/pick-images-command.md)
command collects a workspace's frames, prints the report and writes the chosen
frames as a named image list.

## Rust API

The walk lives in
[pick_images/pick.rs](../../../crates/sfmtool-core/src/analysis/pick_images/pick.rs),
with its inputs in
[capture.rs](../../../crates/sfmtool-core/src/analysis/pick_images/capture.rs),
its sources in
[source.rs](../../../crates/sfmtool-core/src/analysis/pick_images/source.rs)
and its report in
[report.rs](../../../crates/sfmtool-core/src/analysis/pick_images/report.rs),
all re-exported from `sfmtool_core::analysis::pick_images` beside the frame
pair matching it uses. It is bound as `sfmtool.analysis.pick_images`, with
`CaptureImage`, `CaptureFrame` and `CaptureSequence`.

```rust
/// Where each image of a capture is and where its `.sift` file goes.
pub struct CaptureImage { pub image_path: PathBuf, pub sift_path: PathBuf }

/// One instant: one image, or one per rig sensor, the reference sensor first.
pub struct CaptureFrame { pub number: i64, pub images: Vec<CaptureImage> }

/// One sequence, in file-number order, the pattern each sensor's list entry
/// uses, and the reference sensor's camera, at any size of the frames' aspect.
pub struct CaptureSequence {
    pub patterns: Vec<String>,
    pub frames: Vec<CaptureFrame>,
    pub camera: Option<CameraIntrinsics>, // None: the pilot vote's, or no term
}

/// A sequence's index and a frame's position in it, from 0.
pub struct FrameId { pub sequence: usize, pub frame: usize }

/// Makes the `.sift` files of a capture's frames exist.
pub trait FrameSource {
    /// How many frames it works on at once; 0 when it does no work ahead.
    fn concurrency(&self) -> usize;
    /// Start on these frames, in place of the last prediction; return at once.
    fn prefetch(&mut self, frames: &[(FrameId, &CaptureFrame)]);
    /// Block until every image of these frames has its `.sift` file.
    fn wait(&mut self, frames: &[(FrameId, &CaptureFrame)], progress: &Progress)
        -> Result<(), FrameSourceError>;
    /// Stop the work no wait asked for; the frames it wrote files for, sorted,
    /// and its workers' time.
    fn finish(&mut self) -> SourceWork;
}

pub struct SourceWork { pub written: Vec<FrameId>, pub times: SourceTimes }

/// A source's workers' time, on threads other than the walk's.
pub struct SourceTimes {
    pub workers: usize,   // 0 for a source with no workers
    pub frames: usize,    // frames a worker took up, however their work ended
    pub seconds: f64,     // each such frame's wall time, summed
}

/// Extracts missing `.sift` files with the `sfmtool` tool, as `build_sift_files` does.
pub struct ExtractingSource { /* … */ }
impl ExtractingSource {
    pub fn new(options: BuildSiftFilesOptions) -> Result<Self, BuildSiftFilesError>;
}

/// Reads `.sift` files that already exist; a missing one is an error.
pub struct ReadOnlySource;

pub enum FrameSourceError {
    Missing { frame: FrameId, path: PathBuf },
    SiftPath { frame: FrameId, sift_path: PathBuf, expected: PathBuf },
    Extract { frame: FrameId, error: BuildSiftFilesError },
    Panicked { frame: FrameId, message: String },
    Cancelled,
}

pub struct PickImagesOptions {
    pub target_step_percent: f64,  // 10.0, positive: the base target
    pub max_density_gain: f64,     // 3.0, finite, at least 1; 1 turns the term off
    pub step_band: f64,            // 0.3, in (0, 1)
    pub neighbour_blur_ratio: f64, // 0.85, in (0, 1)
    pub min_step_matches: usize,   // 600, at least 1: the match floor
    pub forest: KdForestParams,    // KdForestParams::balanced()
    pub pair: FramePairOptions,    // FramePairOptions::default()
    pub prefetch: bool,            // true; changes no choice, only the work ahead
    pub pilot_vote: bool,          // true; a sequence with no camera takes the pilot vote's
}

pub fn pick_images(
    sequences: &[CaptureSequence],
    source: &mut dyn FrameSource,
    options: &PickImagesOptions,
    progress: &Progress,
) -> Result<PickImagesReport, PickImagesError>;

pub enum PickImagesError {
    Options { name: String, reason: String },
    Sequence { reason: String },
    Source(FrameSourceError),
    ReadSift { path: PathBuf, source: SiftError },
    Pair { a: FrameId, b: FrameId, images: Box<[PathBuf; 2]>, error: FramePairError },
    Cancelled,
}
```

**Why a source that prefetches and waits.** The walk decides which frame to
read next from what it read last, so it cannot be handed its frames in
advance, and extraction, not matching, is most of a cold run's time. A source
that is only asked for a frame when the walk needs it leaves the extractor
idle while the walk matches and the walk idle while one frame is extracted.
So the walk tells the source what it knows it will read
([Run-ahead](#run-ahead)) with `prefetch`, which starts the work and returns
at once, and blocks in `wait` only for the frames it is about to read. The
source is asked only to make the files exist, not to return features: the
files are on disk, the reader already reads and checks them, and what stays
in memory is bounded ([Sources](#sources)). `finish` stops the work no wait
asked for, so no worker goes on after a run, and says which frames the source
wrote files for, which the report counts. The trait is public so a test, or
another caller, can supply its own; the two sources here are the extracting
one, for a workspace whose feature tool is `sfmtool`, and the read-only one,
for files another tool already extracted.

**The camera belongs to the sequence.** The local density term measures each
chosen step with the camera its frames were taken with, and two sequences of
one capture can come from two cameras, so the camera is a field of
`CaptureSequence` rather than an option. It may be at another resolution than
the frames, as a calibration often is, and the walk scales it to the frames'
size ([The local density term](#the-local-density-term)). A sequence with no
camera first runs the pilot vote, which finds it a camera from its own
frames ([The pilot vote](#the-pilot-vote)), so the library and the command
choose the same frames for it. A caller that wants such a sequence walked
without the term, the same walk as at a maximum gain of 1, turns
`pilot_vote` off.

**Positions, not file numbers.** A `FrameId` names a frame by its position in
its sequence, and every rate is a step per position, so a sequence numbered in
steps of 2 has the same rate as one numbered in steps of 1. The report names
frames the same way; `sequences[id.sequence].frames[id.frame].number` is the
file number.

**The errors.** `Options` names a field out of range (`forest.` and `pair.`
prefix the nested ones, which are checked here, before anything is read, with
the checks `FrameFeatures::new` and `match_frame_pair` make). `Sequence` covers
no sequences, a sequence with no frames, a frame with no images or with another
number of images than its sequence's first frame, a pattern count that differs
from the sensor count, frame numbers not in increasing order, and two images
with one `.sift` path. `Source` is a frame the
walk waited for that the source could not make exist, naming the frame: a
missing file for the read-only source, and for the extracting source an image
that cannot be read or a file that cannot be written (`Extract`, with the
`BuildSiftFilesError::Image` or `Write` that names the path), a `sift_path`
other than where the extraction writes it (`SiftPath`), or a worker that
panicked, which is a bug and is reported rather than left to hang the wait
(`Panicked`). A frame that fails but is never waited for is no error, since
whether a worker reached it depends on timing. `ReadSift` is a `.sift` file that
cannot be read, or whose readings or features break the format's rules, such as
a negative sharpness or a feature count that disagrees with the metadata. Its
`source` names the file, and its message is the whole message: for a missing
file `SiftError::IoPath`, for a version 1 file `SiftError::VersionNoLongerRead`,
and for a damaged file or a broken rule `SiftError::InFile`, which holds the
path and the error that says what is wrong. `Pair` is two frames whose
reference images differ in size, or an essential split camera of another size
than the frames, the two `FramePairError`s the options checks leave
possible. `Cancelled` is a set cancel flag. No caller input panics
([STANDARDS.md § Caller input never panics](../../STANDARDS.md#caller-input-never-panics)).

**A `Progress`.** A walk over a long video runs for minutes, mostly in
extraction. `pick_images` opens the phase `walk`, reports
the count of frames read after each wait on the source, the one count it
reports, in the unit `frames`,
reports the count of pairs matched as the value `pairs_matched` after each
pair, and checks for cancellation before every wait and every pair it
matches. Inside `walk`, each pilot vote runs in a phase `pilot vote`, which
ends with an info message saying what the vote found
([The pilot vote](#the-pilot-vote)), so a caller that prints messages as
they arrive shows the vote's result while the walk goes on. A wait that blocks reads the cancel flag and reports the value
`source_frames_ended` every 50 ms, so a cancellation stops it within that
time and a caller whose sink checks for a signal, as the binding's does, sees
one while the workers extract
([STANDARDS.md § Long-running functions take a Progress](../../STANDARDS.md#long-running-functions-take-a-progress)).
The workers run on threads of their own, which cannot hold the caller's
`Progress`; each runs its job under a `Progress` whose cancel flag is the
pool's stop flag, which a cancelled wait and `finish` set, so a worker stops
at the extraction's next check, before its extraction or its write.

**Example.**

```rust
use sfmtool_core::analysis::pick_images::{pick_images, ExtractingSource, PickImagesOptions};
use sfmtool_core::features::sift::BuildSiftFilesOptions;
use sfmtool_core::progress::Progress;

// The workspace's feature_options and feature_prefix_dir.
let mut source = ExtractingSource::new(BuildSiftFilesOptions::sfmtool_defaults())?;
let report = pick_images(&sequences, &mut source,
                         &PickImagesOptions::default(), &Progress::none())?;
let numbers: Vec<i64> = report.sequences[0].chosen.iter()
    .map(|&p| sequences[0].frames[p].number).collect();
```

### The report

`PickImagesReport` holds one `SequenceReport` per sequence, every frame read
(`FrameReading`: its id and each sensor's readings, the sharpness, the
gradient structure tensor and the axis ratio and coherence derived from it)
in the order read, every pair matched (`MeasuredPair`, with its
`FramePairStats`) in the order matched, `frames_extracted`, per frame read,
whether the source wrote its `.sift` files in this run rather than finding
them up to date, and `frames_extracted_unread`, how many frames the source
wrote files for that the walk never read, the predictions it did not follow.
That count is the one part of the report that depends on how far ahead the
walk predicts and how fast the source works. A `SequenceReport` holds the
chosen positions, every accepted step (from, to, its statistics, its rate
and its `StepKind`: `InBand`, `AboveBand`, `Bracketed`, `AtLimit`,
`AtFloor` or `BelowBand`, and its `StepDensity`), the swaps of frames blurred
against their neighbours, each as candidate and chosen frame, the count of
frames the walk read, its `DensityTerm`, and its `PilotVote`, `None` when
no pilot vote ran. The report's `times` say where the call's wall time went
([Times](#times)).

```rust
/// One accepted step's target and the local density term's reading of it.
pub struct StepDensity {
    pub target_percent: f64,  // the target the step was walked with, base / gain
    pub gain: f64,            // from median_measure; 1 with the term off
    pub median_measure: f64,  // of the last three steps before this one; 1 before the first
    pub essential_split: Option<EssentialSplitOutcome>, // the step's, None with the term off
    pub focal_factor: f64,    // the focal the step's split was kept at, over the camera's
    pub measured_pair: Option<DensityPair>, // the pair the measure was read from; None with the term off
    pub measure: f64,         // the step's measure, which later steps' medians take in
}

/// The pair a step's measure was read from, and the P50 gate it was held to.
pub enum DensityPair {
    Step { p50_gate_deg: f64 },               // the step itself, its split above
    Reference {                               // a reference pair from the step's first frame
        to: usize,
        step_percent: f64,
        matched_for_measure: bool,            // matched for the measure, not by the walk before
        essential_split: EssentialSplitOutcome,
        focal_factor: f64,
        p50_gate_deg: f64,
    },
    WideParallax { to: usize, p50_gate_deg: f64 }, // none: the step's own P50 rules the pair to `to` out
}

/// Whether a sequence's walk had the local density term.
pub enum DensityTerm {
    On { focal_px: f64 },     // the camera's focal at the frames' size
    Off(DensityTermOff),
}

pub enum DensityTermOff {
    MaxGainOne,                                       // max_density_gain is 1
    NoCamera,                                         // the sequence has none
    CameraShape { camera: [u32; 2], frames: [u32; 2] }, // another aspect ratio
    CameraRefused { problem: String },                // the split refuses the camera
}
```

```rust
/// What a sequence's pilot vote found, and whether the walk measured with it.
pub struct PilotVote {
    pub frames: Vec<usize>,        // the positions voted on
    pub frames_read: usize,        // the frames the pilot walk read
    pub features: usize,           // the features clustered; 0 with no vote
    pub clusters: usize,
    pub camera_model: Option<&'static str>, // "Pinhole" or "SimpleFisheye"
    pub confirmed: Option<bool>,   // of a fisheye verdict only
    pub focal_px: Option<f64>,     // the consensus, at the frames' size
    pub pool_spread: Option<f64>,  // of the votes behind the consensus
    pub n_pool: usize,
    pub n_epipolar: usize,
    pub n_rotation: usize,
    pub outcome: PilotOutcome,
    pub seconds: f64,              // wall time of the clustering and the vote; 0 with no vote
}

pub enum PilotOutcome {
    Used,                                 // the walk measured with the vote's camera
    TooFewFrames { min_frames: usize },   // the pilot walk chose fewer, and no vote ran
    NoConsensus,                          // the vote reached no consensus focal
    WideSpread { max_pool_spread: f64 },  // the pool spread is above the bound
}
```

`DensityTerm` serializes as `{"status": "on", "focal_px": …}` or
`{"status": "off", "reason": "no_camera"}`, with a `CameraShape`'s `camera`
and `frames` and a `CameraRefused`'s `problem` beside its reason, and
`PilotOutcome` as `{"status": "used"}`, `{"status": "too_few_frames",
"min_frames": 3}`, `{"status": "no_consensus"}` or `{"status":
"wide_spread", "max_pool_spread": 0.35}`. A sequence whose pilot vote is not
used has no camera, and its term is off with the reason `no_camera`.
`DensityPair` serializes with its kind under `pair`: `{"pair": "step",
"p50_gate_deg": 0.5}`, `{"pair": "reference", "to": …, "step_percent": …,
"matched_for_measure": …, "essential_split": {…}, "focal_factor": …,
"p50_gate_deg": 0.2}` or `{"pair": "wide_parallax", "to": …,
"p50_gate_deg": 0.2}`.

Every type serializes with `serde`, a number that is not finite as `null`, so
a caller writes the whole report as JSON as it is.

Each `FramePairStats`, of a pair and of a step, carries the pair's essential
split ([frame-pair-matching.md § The essential split](frame-pair-matching.md#the-essential-split))
when `pair.essential_split` gives a camera, as `{"status": "measured", …}` or
`{"status": "not_measured", "matches": …, "reason": …}`, and `null` when it
gives none. The walk decides nothing from those splits, and
`PickImagesOptions::default()` gives no camera, so a default walk measures
none there and `essential_split` is `null` in every pair. The local density
term's split of a step is its `StepDensity::essential_split`, in the same
form, measured with the sequence's camera.

### Times

`PickImagesReport::times` says where the call's wall time went, so that a
caller can tell a run's waiting for extraction from its matching and from
the pilot vote. The work overlaps: the source's workers extract while the
walk matches, and a match is itself parallel. So every figure is defined by
the thread it is measured on, and only figures of one thread are added up.

```rust
pub struct PickImagesTimes {
    pub total_seconds: f64,                 // the call, from its start to its return
    // The walk's thread, the thread that called pick_images:
    pub checking_input_seconds: f64,        // the options and the sequences
    pub waiting_for_frames_seconds: f64,    // blocked in FrameSource::wait
    pub reading_sift_metadata_seconds: f64, // each frame's metadata and readings
    pub reading_sift_features_seconds: f64, // positions and descriptors, for pairs and the pilot vote
    pub building_forests_seconds: f64,      // each frame's KD-forest
    pub matching_seconds: f64,              // the mutual matches of each pair and their statistics
    pub essential_split_seconds: f64,       // each accepted step's split, with the term on
    pub pilot_vote_seconds: f64,            // every PilotVote::seconds, summed
    pub stopping_source_seconds: f64,       // FrameSource::finish
    pub other_seconds: f64,                 // the rest of total_seconds
    // The source's workers, on threads of their own:
    pub source: SourceTimes,
}
```

**The walk's thread.** Each figure from `checking_input_seconds` to
`stopping_source_seconds` is the wall time of one kind of call on the walk's
thread, summed over the calls: a timer starts and stops around each call, not
around each feature or match. No timed call contains another, so no moment is
counted twice, and `other_seconds` is what is left of `total_seconds`: the
walk's own decisions, the predictions passed to the source, the checks for
cancellation and assembling the report. The ten figures add up to
`total_seconds`. The walk's share of extraction is
`waiting_for_frames_seconds`, the time it was blocked waiting for frames it
was about to read; extraction the workers finished ahead of the walk costs
it nothing. Each figure is wall time, so while the workers keep every core
busy the walk's own calls take longer than they take alone: a match runs on
the rayon pool the extraction runs on. The first open of a `.sift` file a
worker has just written can also cost far more than later ones, idle or not:
on Windows with real-time antivirus scanning, about 20 ms against 0.2 ms, the
scan of the new file on its first open. A frame's first open is its metadata
read, after the source reports the file written, so that cost is in
`reading_sift_metadata_seconds`, not in the wait. A run whose files already
exist shows what each call costs alone.

**The pilot vote.** `PilotVote::seconds`, and so `pilot_vote_seconds`, is
the clustering of the pilot frames' features and the focal vote on the
clusters, from the moment their features are read to the vote's end. The
pilot walk's waits, reads and matches, and the reading of the features
clustered, are in the other figures, so a slow source makes the pilot's
waits longer and leaves its vote's time as it is.

**The workers.** `source` is the extracting source's workers' time, which is
not part of the walk's: `workers` is how many ran, `frames` how many frames
a worker took up, whether it then wrote files, found them up to date, failed
or was stopped, and `seconds` each such frame's wall time, from the moment a
worker took it up to the moment its work ended, summed over the frames. The
workers run at the same time as each other and as the walk, so `seconds` is
not CPU time and may be several times `total_seconds`. The read-only source
has no workers, and its `source` is all zero.

The times are the one part of the report besides `frames_extracted_unread`
that differs from run to run. The timers read the clock before and after
each timed call, about 0.1 µs a call and a few calls per frame read, which
is nothing next to the calls they time.

## The algorithm

Picking runs in three stages: check the input, walk each sequence, and
assemble the report. The sequences are walked one after another.

### Words

- A **frame** is one instant of the capture: one image, or for a rig the
  images of all its sensors at that instant. A frame is **read** when its
  `.sift` files are read, just after the walk has waited on the source for
  it. It is **predicted** when the walk asks the source to prefetch it.
- The **step** between two frames is the median displacement of their mutual
  matches in percent of the image's long side, from the reference sensor's
  images ([frame-pair-matching.md § The step](frame-pair-matching.md#the-step)).
- The **rate** is a step divided by the number of positions between the two
  frames.
- The **match floor** is `min_step_matches` mutual matches. A step
  **holds** when it goes to the next frame, whatever its matches, or when it
  goes beyond the next frame and keeps at least the match floor; a step
  beyond the next frame that keeps fewer is **short of the floor**.
- The **base target** is `target_step_percent`. A step's **target** is the
  base target divided by the step's **gain**, which the local density term
  sets from the steps chosen before it, and is 1 with the term off
  ([The local density term](#the-local-density-term)).
- The **band** is `target × (1 ± step_band)` around the step's target: 7% to
  13% at the defaults and a gain of 1.

### The match floor

A solve follows a capture through the tracks that consecutive chosen frames
share: the more of the scene two consecutive chosen frames show as the same
points, the more tracks link them, and the more views each of those tracks
has. The mutual matches of a pair count those shared points, and they fall
as the frames move apart, at a rate the step alone does not show: two
captures whose neighbouring frames move by the same step can lose matches
with the distance at very different rates, as their scenes' depth and
texture and their cameras' motion differ. So the walk keeps every step beyond
the next frame at or above the match floor, an absolute count of
`min_step_matches` mutual matches, whatever its step. The floor is a count rather than a fraction of
the matches the next frame keeps, since the share of those that a step of the
target keeps differs widely from one capture to another, and a fraction that
leaves a video's steps alone passes over the frames of a capture whose
matches fall fast.

The step to the next frame is not held to the floor, and is always taken: it
is the shortest step there is, and passing over no frame it loses nothing a
shorter step would keep. A capture whose neighbouring frames match with fewer
matches than the floor so keeps every frame, as a capture already subsampled
from a video, or a set of photographs taken one after another, needs. In a
video the floor binds only where its matches fall fast: elsewhere a step of
the target keeps more than the floor, and the floor changes nothing.

Since the next frame is always taken, a stretch of frames that match nothing,
such as frames of a covered lens or of a camera swung too fast, is walked one
frame at a time, and every one of its frames goes into the list. Nothing
breaks the walk or restarts it, and nothing is left out of the list for
matching badly: the solve ignores the frames that do not connect to the
others, and a solve that splits there splits whatever the list holds. The
floor is the walk's one count of matches.

### The walk

The walk chooses the sequence's first frame and repeats from the last chosen
frame `f` until it chooses the sequence's last frame. The **recent steps**
are the last three accepted steps that kept the match floor, and the
**recent rates** their rates. A step's **reach** is the farthest frame it
may aim at: `f` plus twice the longest span it has measured, of the recent
steps and of its own candidates that held below the band, and at most the
sequence's last frame ([The reach](#the-reach)).

1. **Predict.** With recent rates, the candidate is `c = f + target / rate`,
   rounded, at least `f + 1` and at most the step's reach, with the
   rate their median and the target the step's own. The rates are steps per
   position whatever target their steps had, so a change of target moves the
   prediction with it. With none, at the start of the sequence and after a
   step to the next frame that kept fewer matches than the floor, the
   candidate is `f + 1`: the walk measures the step to the next frame first,
   and when that step holds and is below the band, its first re-aim (step 4)
   aims from the next frame's rate, which is the step's prediction and does
   not count as a re-aim.
2. **Measure** the step `m` from `f` to `c`.
3. **Decide.**
   - `c` is `f + 1` and keeps fewer matches than the floor: settle on it,
     as stopped at the floor. Matches fall with the distance, so every step
     beyond it would keep fewer too.
   - The step is short of the floor: `c` is too far, whatever its step.
     Search towards the floor (step 4).
   - `m` in the band: settle on `c`.
   - `m` above the band: re-aim. When `c` is `f + 1`, the motion per frame
     is wider than the band, and `c` is settled on.
   - `m` below the band: settle on `c` when it is the last frame; otherwise
     re-aim.
4. **Re-aim** to `c' = f + (c − f) · target / m`, kept strictly between the
   largest candidate measured below the band and the smallest measured
   above the band or short of the floor, and at most the step's reach. A
   re-aim the reach stops is a **probe**: it does not count as a re-aim,
   and when it measures below the band it doubles the reach, so the walk
   reaches any distance in as many probes as the doublings it takes. After
   a candidate short of the floor, the next is instead the middle of the frames left between them,
   rounded up, so that the walk finds the farthest frame that keeps the floor
   in a few tries rather than one frame at a time; those tries do not count
   as re-aims. When no frame is left between them, they lie one frame apart,
   and the one below is settled on: as stopped at the floor when the one
   above it is short of the floor, and otherwise as bracketed, the two lying
   on either side of the band. After four re-aims without reaching the band,
   the walk settles on the largest candidate measured below the band, or,
   when it measured none, on `f + 1`.
5. **Settle** on the frame by judging it against its neighbours
   ([Blur](#blur)). When it is not blurred against them, it is accepted.
   When it is, the walk tries, sharpest first, the neighbours it is blurred
   against that lie after `f` and before the nearest candidate measured short
   of the floor and are not themselves blurred against it on any sensor, and
   accepts the first whose step holds and is no longer than the band and no
   shorter than the band or the candidate's own step. The sharpest is the
   neighbour whose sharpness over the candidate's, the least over the
   sensors, is highest; ties go to the nearer, then the earlier. The swap is
   reported. When no neighbour qualifies, the candidate is accepted.
6. **Accept** the frame. A step that keeps the floor adds its rate to the
   recent rates; a step to the next frame that keeps fewer clears them, so
   the next step measures its next frame first rather than aiming from a
   rate measured before the matches fell. With the local density term, the
   step's measure is read, from the step or from a reference pair, and the
   next step's target set
   ([The local density term](#the-local-density-term)).

### The reach

The step is the median displacement of a pair's mutual matches, and over a
long span it need not grow with the span. Frames far apart share mostly the
distant part of the scene, whose displacement is small, so a pair hundreds
of frames apart can read a step in the band while the frames between them
read steps above it. On a video that starts almost still, the first
prediction, from the next frame's rate of a few hundredths of a percent, lands
hundreds of frames on; a candidate there can read in the band and be
accepted, and the steps after it, predicted from that step's small rate,
overshoot in the same way. A step that long leaves too few frames for the
local density term to read a near foreground, and which far frame happens
to read in the band depends on where the walk starts.

So a step aims no further than twice the longest span it has measured. At
the start of a sequence, and after a step to the next frame that kept fewer
matches than the floor, the only span measured is the next frame's, and the
walk probes outward by doubling, 1, 2, 4, 8 and on, until a candidate
reaches the band or the floor stops it; after that the recent steps' spans
bound the prediction. The factor of 2 matches the band's width, whose ends
are about 2 apart (`1.3 / 0.7`): where the step grows with the span, a
candidate at twice a span measured below the band reads at most about twice
that step, close to the band rather than far past it. A probe costs one
pair match, and the walk probes only where the step it wants is more than
twice the longest it has measured: a few times at the start of a sequence,
and where the motion slows to under about half its recent speed.

**Every step holds.** A step to the next frame always holds, and the search
of step 4 only settles beyond the next frame on a frame whose step keeps the
floor, so a step cannot fail: no step is retried, no gap is filled in by
halving, and the walk never stops before the last frame. Where the matches
fall fast, the floor search shortens the steps; where the next frame itself
keeps fewer than the floor, the walk takes every frame.

Every target and band of a step is the step's own, from step 1's prediction
to the band a swap is held to in step 5; the match floor is the same for
every step.

**What is never read.** A frame the walk does not read lies between two
chosen frames, inside a step that held. A frame within 2 positions of a
chosen candidate is read, and is measured only if it is tried in the
candidate's place. A frame the local density term reads for a reference
pair lies inside the step it measures. A frame the walk predicted and did not read may still
have been extracted ([Run-ahead](#run-ahead)).

### The local density term

The step is the median displacement of a pair's matches, so it measures the
bulk of what the frames show. Where a near foreground passes in front of a
distant view, the distant points are most of the matches, and they move
across the image mostly with the camera's turn, with almost no parallax; the
near points move many times as far for the camera's travel, and leave the
view, or change in appearance, within fewer frames. A step of the target then
gives the near points few views each, at wide angles from one another, while
a solve needs them in more frames to follow and place them. The local
density term shortens the steps there.

It reads a pair's **essential split**
([frame-pair-matching.md § The essential split](frame-pair-matching.md#the-essential-split)):
the parallax of each match once the rotation between the frames is taken out,
at the sequence's camera. A pair's **measure** is its parallax P90 over its
parallax P50 when the split was measured with at least 50 inliers, a P90 of
at least 0.2° and a P50 above 0 and below the pair's **P50 gate**; otherwise
it is 1. A measure well above 1 says that most matches have almost no
parallax and a tenth of them or more have many times as much: a near
foreground in front of a distant view. The three conditions keep the measure
to that case:

- the P50 below the gate leaves alone a pair whose median match already has
  a wide parallax, a scene near enough throughout for the base target;
- the P90 of at least 0.2° leaves alone a camera turning on the spot, whose
  parallax is the match noise everywhere and whose ratio is a ratio of noise;
- the 50 inliers leave alone a pair whose split rests on too few matches.

After each step it accepts, the walk reads the step's measure and takes the
**median measure** `M` of the last three steps, or of as many as there are
at the start; before the first step `M` is 1. The next step's **gain** is
`g = clip(M / 2.5, 1, max_density_gain)` and its target the base target over
`g`. A median of three keeps one step's reading from moving the target, and
2.5 is the measure at which the gain starts to rise, so a scene whose parallax
spreads by up to that factor keeps the base target. The gain reaches the
maximum, 3 by default, at a measure of 7.5. A near foreground shortens the
steps once two of the last three steps read it, and the shortening ends once
two of them no longer do. At the start of a sequence the first step's
measure alone sets the second step's gain, and the mean of the first two,
the median of two, sets the third's.

**The pair measured.** The measure depends on the length of the pair it
reads. A pair a few percent of the long side apart keeps the near matches
and reads the spread of their parallax. A longer pair loses the near matches
first, so its P90 falls, and its P50 grows with the distance travelled until
it passes the gate. Were each step measured itself, a walk at a gain of 1,
taking long steps, would read measures near or below 2.5 and keep its gain
at 1, while a walk at the maximum gain, taking short steps, would read high
measures and keep its gain there: the gain would feed back through the step
length, and which of the two a walk settled in would depend on where it
started. So the term reads every step's measure at about one length, the
**reference step** `R`, the base target over `max_density_gain` (3.33% at
the defaults), the step the walk takes at the maximum gain.

After accepting the step from `f` to `c`, of step `s` over `L = c − f`
frames:

1. A step of at most `1.3 R`, or one whose step is not finite, is measured
   itself, with the **step gate** of 0.5°. A walk near the maximum gain takes
   steps this short, so there it measures nothing more. The factor 1.3, and
   the 0.7 below, are the ends of the default band around `R`.
2. A longer step is measured by a **reference pair** from `f`, with the
   **reference gate** of 0.2°. The frame the step's rate puts the reference
   step at is `k = round(L · R / s)` positions on, kept within `[1, L]`.
   - When the step's own split has at least 50 inliers and its P50 times
     `k / L` is at least the reference gate, no pair is measured and the
     measure is 1. The parallax of a scene near throughout grows about in
     proportion to the distance travelled, so the pair `k / L` as long reads
     about that P50, at or above the gate; this spares the read and the match.
   - Otherwise the reference pair is a pair from `f` the walk has already
     matched and kept the positions of, whose step is within `0.7 R` to
     `1.3 R`, the one nearest `R` in ratio and the first on a tie. These are
     the step's own candidates, and, early in a sequence walked after a pilot
     walk, the pilot's pairs. Measuring one costs a split and no frame read.
   - With none, it is the pair from `f` to the frame `k` positions on, which
     the walk reads, when it has not, and matches. That frame lies inside the
     step. It is `c` itself only for a step of one frame, or of two whose
     rate rounds to both, and the step is then measured itself with the
     reference gate.

The two gates differ because a reference pair is a short pair. On a scene
near throughout, whose steps already serve a solve at the base target, a pair
of the reference step has a P50 of about 0.2° to 0.45°, and a P90 over P50
that can pass 2.5; a distant view behind a near foreground keeps its P50 well
under 0.2° at that length. With the step gate a reference pair would raise
the gain over such a scene and add frames that bring a solve nothing, and
with the reference gate it does not. The step itself keeps the step gate, so
a walk that a near foreground put near the maximum gain keeps reading it
while its P50 at that length stays under 0.5°. The gate a pair of about the
reference length is held to thus depends on whether the walk took it as its
step: over a stretch whose P50 at the reference step lies between the two
gates, a walk at the maximum gain reads the foreground and keeps its gain,
and a walk at a gain of 1 does not raise it.

**The focal search.** A focal error leaves parallax on the rotation: the
rotation fitted with the wrong focal misplaces each ray by about the
rotation times the error, so the P50 of a turning pair rises by about
`k · rotation · |error|`, with `k` near 1 for a focal that is too short and
a small fraction of 1 for one that is too long. A focal a few percent short
lifts a distant view's P50 over the gate on a pair that turns a few degrees,
and hides the near foreground; a pilot vote's focal can be that far off. So
each split the term measures, the step's and the reference pair's, is
measured at the camera's focal times `1 + 0.03 i` for `i` from −4 to 4, every
focal of the camera scaled alike (`IntrinsicAdjustment::focal`), and the one
with the smallest P50 among those with at least 50 inliers is kept, the
earliest on a tie, the camera's own first. The P50 rises steeply below the
true focal and slowly above it, so its smallest value lies near the true
focal, and the range of ±12% holds a pilot vote's focal error of several
percent with room on either side. The search does not run, and the camera's own
focal is kept, when the split at the camera's focal has a rotation below
0.5°, where a focal error leaves little parallax, or a P50 less 0.12 times
its rotation in degrees of at least 0.5°: 0.12° per degree is the most an
error within the range adds, so no focal in it brings that pair under either
gate. It does not run for an `EQUIRECTANGULAR` camera either, whose scale is
known exactly from the image size. The focal the split was kept at is reported
as a factor of the camera's. The search changes no camera outside the term's
measure.

Only accepted steps are measured: the candidates the walk tries are matched
without a split, and the walk keeps the matched positions of each until its
step is accepted. The accepted step's split is measured from them
([frames.rs](../../../crates/sfmtool-core/src/analysis/pick_images/frames.rs)
`measure_split`), the same positions in the same order that a second match
of the pair with the split set would find, and so is a reference pair's. The
term costs at most nine essential fits for the step and nine for a reference
pair, a few milliseconds each, and at most one frame read and one pair match
per chosen frame, against the extraction of the frames the shorter steps
add. The pairs of the report carry no split; a pair matched for a reference
pair is among them.

**The camera.** The split measures with the sequence's camera scaled to the
frames' size: every focal and the principal point times the frames' long
side over the camera's, when the two aspect ratios are within 0.001 of each
other, the bound `sfm solve` holds a `.camrig` camera's images to. Its
distortion parameters act on normalized coordinates or angles and need no
scaling. Every camera model the split maps rays with is measured with, the
pinhole family and the fisheye models alike. The term is off, and the walk
aims every step at the base target, when:

- `max_density_gain` is 1 (`MaxGainOne`), and no split is measured;
- the sequence has no camera (`NoCamera`);
- the camera's aspect ratio is not the frames' (`CameraShape`);
- the split refuses the camera, scaled (`CameraRefused`): a focal that is
  not positive and finite, a principal point that is not finite, or
  rolling-shutter rates on a model other than `SFMTOOL_PINHOLE`.

With the term off, every gain is 1 and every target the base target, so the
walk chooses exactly what it chooses with no camera.

### The pilot vote

With `pilot_vote` on, its default, and a maximum gain above 1, a sequence
with no camera takes the camera of a focal vote on its own frames
([pilot.rs](../../../crates/sfmtool-core/src/analysis/pick_images/pilot.rs)).
A sequence given a camera keeps it and runs no pilot, and at a maximum gain
of 1 no pilot runs, since the term it would serve is off.

1. **The pilot walk.** The walk runs from the sequence's first frame without
   the local density term, every gain 1, and stops once it has chosen 30
   frames, or at the sequence's last frame. Those are the first 30 frames the
   walk with no camera chooses.
2. **The vote.** The first 1,500 features of each of those frames' reference
   images, the features a `.sift` file lists first, are clustered into tracks
   by the background-floor matcher at its defaults
   ([track-cluster-matching.md](../features/track-cluster-matching.md)), and
   the tracks go to the focal vote with the camera-model columns chosen by the
   evidence, seed 0 and one draw
   ([estimate-intrinsics.md](../geometry/estimate-intrinsics.md)): the same
   clusters and the same estimate as `sfm match --cluster --max-features
   1500` followed by `sfm estimate-intrinsics --model auto` on them, made in
   memory, with nothing written. The frames are in their order in the
   sequence, which is the
   [image name order](../../formats/archive-io-crate.md#image-name-order)
   `sfm match` puts them in. The image size is the frames' size, as their
   `.sift` files record it.
3. **The camera.** The vote's camera is at its consensus focal, at the
   frames' size, with the principal point at the image centre, where the
   vote places it: an equidistant fisheye for a fisheye verdict, confirmed or
   not, and a pinhole otherwise. A fisheye verdict with no certified rotation
   votes is measured with as a fisheye all the same: the vote calls a pinhole
   capture a fisheye only where its pinhole votes are weak, and the walk's
   band and match floor bound what a wrong model changes.
4. **The walk.** The walk then starts again from the sequence's first frame,
   with the vote's camera as the sequence's. Every frame the pilot read stays
   read and every pair it matched keeps its statistics, so where the walk
   takes the pilot's steps again, as it does until a gain above 1 shortens
   one, it waits for no frame, decides from no match a second time and
   reads no frame's features. It measures each accepted step's essential
   split from the matched positions the pilot kept: the pilot's walk keeps
   those of every pair it matches, where any other walk keeps only those of
   the step it is taking. The report's frames and pairs hold the pilot's
   with the walk's, each once.

The camera is not used, the term is off with the reason `NoCamera`, and the
walk is the one with no camera, when:

- the pilot walk chose fewer than 3 frames (`TooFewFrames`). The consensus
  needs two pooled votes, and two frames are one image pair, which casts at
  most one, so no vote runs;
- the vote reached no consensus focal (`NoConsensus`), among them a vote on
  frames whose features form no tracks;
- the vote's **pool spread**, the interquartile range of the log focals behind
  its consensus, which `sfm estimate-intrinsics` reports as `pool spread (log
  IQR)`, is above 0.35 (`WideSpread`). A spread that wide says the votes
  disagree, as they do on a capture whose motion does not observe the focal,
  such as a camera moving sideways with no turn, and a consensus taken from
  them may be far from the camera's.

A wrong focal changes how many frames the term adds, not whether the frames
it keeps follow the capture: the walk still holds every step to the band and
the match floor.

**What the walk says of it.** The pilot, its walk and its vote, runs in the
phase `pilot vote` of the walk's `Progress`, inside the phase `walk`. When
the vote is judged, the phase ends with an info message
(`vote_message` in [pilot.rs](../../../crates/sfmtool-core/src/analysis/pick_images/pilot.rs))
that names the sequence by its first pattern, gives the verdict's camera
model in words, its focal, its pool spread and the number of frames voted on,
and says whether the local density term measures with the camera:

```text
pilot vote on frames/walk1_%04d.jpg: pinhole camera, focal 1222.3 px, pool spread 0.124, from 30 frames; the local density term measures with it
pilot vote on a_%04d.jpg: pinhole camera, focal 1100.0 px, pool spread 0.512, from 30 frames; the pool spread is above 0.35, so the local density term is off
pilot vote on a_%04d.jpg: no consensus from 8 frames (1 pooled vote), so the local density term is off
pilot vote on a_%04d.jpg: the pilot walk chose 2 frames, and a vote needs at least 3, so the local density term is off
```

The model is `pinhole`, `equidistant fisheye` or `unconfirmed equidistant
fisheye`. The message is the vote's result when it happens; the report's
`PilotVote` is the record of it, which a caller reads at the end. A sequence
that runs no pilot opens no such phase and says nothing of one.

The pilot costs the extraction and matching of its walk, which the walk
after it reuses where it takes the same steps, one cluster match of at most
30 × 1,500 features and one focal vote. `PilotVote::seconds` is the wall
time of the cluster match and the vote alone; the pilot walk's time is in
the report's other times ([Times](#times)).

### Blur

A frame the walk is about to accept is judged against its **neighbours**,
the frames within 2 positions of it on either side, which the walk reads in
one wait. A sensor image is **blurred against its neighbours** when its
sharpness is below `neighbour_blur_ratio` times the sharpest neighbour's on
that sensor, and a rig frame when any of its sensors' images is. Sharpness
depends on what a frame shows as much as on how sharp it is, so a frame
compared with frames of other parts of the scene is judged against other
pictures; a frame a few positions away shows nearly the same scene, so the
less sharp of two such frames is the blurrier one. Every frame about to be
accepted is judged this way, whatever its sharpness.

The comparison is with the sharpest neighbour, not their median, because
blur comes in runs: within a few positions of a blurred frame several
neighbours are often blurred too, their median is then a blurred frame, and
the sharpest is also the frame a swap would take. A stretch whose frames are
all equally blurred is not judged blurred against its neighbours, which
share the blur: the walk crosses it at the band's spacing, and the solve
gets the frames the capture has there.

The ratio errs towards judging a frame blurred against its neighbours. A
swap moves only to a neighbouring frame that is sharper on a sensor by the
ratio and passes the match and band checks, so judging a sharp frame
blurred against its neighbours costs little, while a higher ratio swaps more
of the frames that are blurrier than a neighbour.

The report also carries each image's axis ratio and coherence, which
`ImageReadings::axis_ratio` and `ImageReadings::coherence` derive from the
gradient structure tensor, but blur is not judged from them. They measure the
direction of the gradients, which the scene sets as strongly as motion blur
does: a fisheye's geometry, a slope seen at an angle or a subject made of
lines gives a sharp frame strongly directional gradients, so those readings
would call such sharp frames blurred.

### Rigs

A rig frame is read, judged and chosen with all its sensors, and reading it
reads every sensor's `.sift` metadata. Its motion is measured from the
reference sensor's images only, the first of each frame, since their
displacement describes the rig's motion as well as any
sensor's and the sensors' images need not be the same size. Its sharpness is
judged per sensor against that sensor's own images of its neighbouring
frames, since the sensors look at different parts of the scene; a rig frame
is blurred against its neighbours when any of its sensors is.

## Sources

The extracting source is `sfm sift --extract`'s extraction for the `sfmtool`
feature tool, frame by frame: each image's file is the one `build_sift_files`
writes, at `BuildSiftFilesOptions::sift_path_for_image`, with the same
content, skipped when it is at least as new as its image, and kept on disk
([features/sift.md § Building `.sift` files](../features/sift.md#building-sift-files)).
`ExtractingSource::new` refuses options that describe no extraction and
version 1 settings, as `build_sift_files` does. An image whose
`sift_path` is not where the extraction writes it is `SiftPath`, since the
walk would otherwise read a file other than the one written.

Its workers follow `build_sift_files`: there are `concurrent_images` of them,
or by default the `SFMTOOL_SIFT_EXTRACT_WORKERS` environment variable or the
core count capped so that the images in flight fit in half of physical memory
at the first image's size, counted as doubled or not as the workspace's
options decide for that size, and each decodes, hashes and makes the thumbnail
of its frame's images on its own thread, then extracts and writes on the
rayon pool, which keeps one thread per core. They take the frames a wait is
blocked on first, in its order, then the last prefetch's in its order. A
prefetch replaces the one before: its frames not yet started are dropped
unless the new one lists them too, and a frame started, written or failed is
not started again. A wait puts its frames not yet started ahead of every
prefetched one, and returns the error of the first of its frames, in its
order, that failed.

**Memory.** What stays resident does not grow with the frames extracted:
the files are on disk, and the walk reads a frame's features back from its
file when a pair needs them, holding only the few forests of the pairs near
the current one ([Implementation notes](#implementation-notes)). The pool
holds a state of a few bytes per frame asked for, the error of a frame that
failed, and the image paths of the frames queued, which are at most one
prediction's, five frames or, for a source of `W` workers, `W`
([Run-ahead](#run-ahead)), and a wait's; each worker holds the one frame it
extracts, as many as `build_sift_files` holds in flight under the same memory
cap.

**Cancellation.** A wait that sees the cancel flag sets the pool's stop flag,
drops the queued work, joins the workers and returns `Cancelled`. A worker
stops at the extraction's next check, before its extraction or its write, so
a cancelled run leaves only whole files. `finish` stops the workers the same
way at the end of every run, with a report or an error. A frame counts as
written when any of its images' files was, however its work ended, so a rig
frame stopped or failed between its images counts once among the frames
written, and in `frames_extracted_unread` when the walk never reads it; a
later wait for it extracts only the images still missing. The count is of
frames, as the report's frame list is, not of files.

The read-only source does nothing ahead: its `concurrency` is 0, so the walk
predicts nothing, and its wait checks that each image's `.sift` file exists,
naming the first that does not (`Missing`). A caller whose feature tool is not
`sfmtool` extracts the files first and walks with it.

## Run-ahead

The walk waits for one candidate at a time, or for the frames around a
candidate in one wait. Each frame's extraction already runs on every core,
so the workers the walk can keep busy ahead of it are worth having only for
frames it will read: a frame extracted on a guess that the walk then does
not read takes cores from the frame it is waiting for, and on a capture
whose motion or matches change from step to step most guesses along the
predicted strides are wrong. So the walk predicts only frames it is about to
read in most cases:

- **The next step's first candidate and its neighbours.** When the walk
  settles on a candidate `c`, before it waits for `c`'s neighbours it
  computes the first candidate of the step that would follow if `c` is
  accepted, from the recent rates that accepting `c` would leave (step 1 of
  [The walk](#the-walk)), and prefetches it with the frames within 2
  positions of it, so that they are extracted while the walk reads and
  judges `c`'s neighbours. Unless a neighbour is swapped in, that candidate
  is the next frame the walk measures, and where the motion is steady it is
  accepted and its neighbours read.
- **The frames after a step below the floor.** When accepting `c` would
  leave no recent rates, the walk goes on to read the frames after `c` one
  after another for as long as each keeps fewer matches than the floor with
  the one before, as through a stretch that matches nothing or a set of
  photographs. So it prefetches the `W` frames after `c`, for a source of
  `W` workers; at the end of such a stretch at most `W` of them are
  extracted and not read.
- **The floor search's next tries.** When a candidate is short of the floor
  and the walk moves to the middle of the frames left, it prefetches the
  middles of the two halves on either side of that try, one of which the
  search tries next unless it ends there.

Each prediction replaces the one before. The walk prefetches nothing ahead
of a re-aim, whose candidate depends on the step just measured.

**The determinism rule.** The walk decides only from frames it explicitly
waited for, never from what happens to be ready: every decision reads the
readings and pairs of frames read, and a frame is read only after a wait on
it returns. A prediction only starts work. So the frames waited for, the
frames chosen and every decision in the report are the same with
`prefetch` off or on and for any number of workers; only
`frames_extracted_unread` differs.

## Version 1 files

Every reading comes from a version 2 `.sift` file, which records the sharpness
and gradient structure tensor a version 1 file lacks. A `.sift` file read that
is version 1 is `ReadSift`, carrying the reader's refusal, which names the
file and sfmtool 0.4.1 as the last release that reads it
([sift-file-format.md § Format versions](../../formats/sift-file-format.md#format-versions)).

## Implementation notes

- **One forest per frame, held only while it has a pair to match.** A frame's
  positions and descriptors are read from its `.sift` file
  (`read_sift_positions_descriptors`, which leaves the affine shapes and the
  thumbnail compressed) and its forest built (`FrameFeatures::from_sift`) when
  a pair needs it. The walk holds the last chosen frame's features, read when a
  pair from it is first matched, and those of each candidate of the step it is
  taking, and the accepted candidate's become the chosen frame's, so a frame's
  features are read once for the pairs of one step. A frame's readings, a few
  numbers per sensor,
  are kept for every frame read. A pair's statistics are kept, so a pair is
  never matched twice.
- **Matched positions are kept while a step may still be accepted.** With
  the local density term on, the walk keeps each pair's matched positions,
  two `f32` pairs per match, and drops those of the pairs from a frame once
  it has chosen a later one; the pilot's walk keeps all of its own, at most
  the pairs of its 30 steps, for the walk after it. A walk without the term
  keeps none, and every walk drops those it kept when it ends.
- **Each frame is waited for once.** Every frame passes through one reading
  step that waits on the source for the frames not yet read and reads all
  their `.sift` metadata, which is what makes the report's frame list the
  exact list of frames waited for, in order. The prefetch step only passes on
  the frames not yet read.
- **No duplicate derivations.** The axis ratio and coherence are
  `ImageReadings`' own, the statistics of a pair `match_frame_pair`'s, the
  split of a step `measure_essential_split`'s on the positions
  `match_frame_pair` matched, the same code path a match with the split set
  takes,
  and the medians of the recent rates and of the measures
  `sfmtool_core::numeric`'s.
- **The term's state.** The walk holds the measures of the last three
  accepted steps and the next step's target, gain and median measure, and
  records in each step the three it was walked with. The rule itself, the
  measure and its gates, the choice of the pair measured (`measure_plan`),
  the reading of the measure from it and what the report says of it
  (`read_measure`), the focal search (`focal_searched_split`), the gain and
  the camera's scaling, is in
  [density.rs](../../../crates/sfmtool-core/src/analysis/pick_images/density.rs);
  the walk reads and matches a reference pair's frame and offers the rule the
  pairs it has matched from the step's first frame
  ([frames.rs](../../../crates/sfmtool-core/src/analysis/pick_images/frames.rs)
  `kept_pairs_from`).

## Determinism and precision

The report is the same for the same capture and options: the frame pair
statistics repeat exactly ([frame-pair-matching.md § Determinism and precision](frame-pair-matching.md#determinism-and-precision)),
every decision reads them and the readings in a fixed order, and no hash map is
iterated for an output. The essential split is seeded, so a step's measure,
and the targets after it, repeat too, and so is the pilot vote, whose
`seconds` alone differs from run to run, as the report's `times` do. It is
the same for any source, lookahead and worker count too, but for
`frames_extracted_unread` and the times, by the
[determinism rule](#run-ahead). The readings are kept as `f32`, as `ImageReadings`
holds them, which is enough for readings compared within a capture to about
three digits; the sharpness ratios are compared in `f64`, and widening is
exact.

## Parameters

| Value | Default | Meaning |
|-------|---------|---------|
| `target_step_percent` | `10` | the base target, percent of the long side |
| `max_density_gain` | `3` | the most the local density term divides the base target by; 1 turns it off |
| `step_band` | `0.3` | the band, `target × (1 ± step_band)` |
| `neighbour_blur_ratio` | `0.85` | below this times the sharpest neighbour's sharpness is blurred against the neighbours |
| `min_step_matches` | `600` | the match floor, the mutual matches a step beyond the next frame keeps; at least 1 |
| re-aims | 4 | before the walk settles below the band; the tries towards the floor, the probes and the aim from the next frame's rate are not counted |
| recent rates | 3 | the accepted steps the prediction takes the median of |
| reach | 2 times the longest span measured | the farthest a step aims, from the recent steps' spans and the step's own candidates below the band |
| neighbours | 2 positions on either side | the frames a candidate is judged against for blur against its neighbours |
| measured steps | 3 | the last accepted steps whose median measure sets the gain |
| measure at a gain of 1 | 2.5 | the median measure the gain is `M / 2.5` of |
| inliers | 50 | the fewest a pair's split has for its measure to count |
| parallax P90 | at least 0.2° | for a pair's measure to count |
| step gate | P50 below 0.5° | for the step's own measure to count |
| reference gate | P50 below 0.2° | for a reference pair's measure to count |
| reference step | `target_step_percent / max_density_gain` | the length the term reads a step's measure at |
| reference band | 0.7 to 1.3 times the reference step | a step up to its upper end is measured itself; a matched pair within it is a reference pair |
| focal search | 1 + 0.03 i, i from −4 to 4 | the focals each split is measured at, as factors of the camera's |
| focal search rotation | at least 0.5° | for the search to run on a split |
| prediction below the floor | `W` frames | how far the walk prefetches where it reads every frame, for a source of `W` workers |
| pilot frames | 30 | the frames the pilot walk chooses before the vote |
| pilot features | 1,500 | the first features of each pilot frame the vote's clusters are formed from |
| pilot frames for a vote | at least 3 | fewer run no vote |
| pool spread | at most 0.35 | for the pilot vote's camera to be used |

The re-aims, the recent rates, the reach, the neighbours and the local
density term's and pilot vote's values below them are constants of the module; the prediction below the
floor is the source's `concurrency`. The split itself takes
`EssentialSplitOptions::new`'s defaults: a 3-pixel bound, 512 samples and
seed 0.

## Python bindings

The bindings are in
[analysis/pick_images.rs](../../../crates/sfmtool-py/src/analysis/pick_images.rs).

```python
from sfmtool.analysis import CaptureFrame, CaptureImage, CaptureSequence, pick_images

sequence = CaptureSequence(
    ["frames/walk1_%04d.jpg"],
    [CaptureFrame(n, [CaptureImage(f"frames/walk1_{n:04d}.jpg",
                                   f"frames/features/x/walk1_{n:04d}.jpg.sift")])
     for n in range(1, 6121)],
)

# Extract with the workspace's sfmtool settings, ahead of the walk.
report = pick_images([sequence], feature_options=config["feature_options"],
                     feature_prefix_dir=config["feature_prefix_dir"],
                     target_step_percent=10.0)
# Or read .sift files that already exist.
report = pick_images([sequence])
report["sequences"][0]["chosen"]  # positions of the chosen frames
```

`CaptureImage`, `CaptureFrame` and `CaptureSequence` mirror the Rust structs;
a frame's `images` and a sequence's `frames` are tuples, built once, so
`sequence.frames[id["frame"]]` is the frame a report's id names.
`CaptureSequence` takes its camera as the keyword `camera`, a
`sfmtool.geometry.CameraIntrinsics` or `None`.
`feature_options` and `feature_prefix_dir`, given together, choose the
extracting source, with `concurrent_images` its worker count; with neither,
the source is the read-only one, and one without the other, or
`concurrent_images` without them, is a `ValueError`. `pick_images` takes the
fields of `PickImagesOptions` but `prefetch`, which it leaves on, as
keyword-only arguments, with the pair options
under the names `match_frame_pair` uses and the forest under the names
`FrameFeatures` uses (`preset`, `num_trees`, `leaf_size`, `max_leaf_checks`);
one left out takes the Rust default; `max_density_gain` and `pilot_vote`
are among them. It
gives the pair options no camera, so its report's `essential_split` is `None`
in every pair; a step's split is in its `density`. `progress`, a
`sfmtool.progress.Progress` ([python-progress.md](../../python-progress.md)),
receives everything the walk reports through its `Progress`: the phases
`walk` and `pilot vote`, the pilot's message, the count of frames read and the
values `pairs_matched` and `source_frames_ended`. The report is returned as a
dict of plain values, the report's serde form, with `None` for a number that
is not finite.

```python
from sfmtool.progress import Event, Progress

def show(event):
    match event:
        case Event.Message(text=text):
            print(text)  # the pilot vote's message, as the vote finishes

progress = Progress(on_event=show)
report = pick_images([sequence], progress=progress)
progress.collected().count()  # Count(done=<frames read>, unit="frames")
```

The binding runs the walk through `progress::run` with `Watch::AtEvents`
([python-progress.md § How a binding takes it](../../python-progress.md#how-a-binding-takes-it)):
the walk reports from the thread it runs on, each pair matched, each wait and
every 50 ms of a wait on the workers, while the workers report nothing to it.
The GIL is released while the walk runs. With no `Progress`, or one with no
`on_event`, the walk runs on the calling thread and each event takes the GIL
to run Python's signal handlers; with an `on_event`, the walk runs on a thread
of its own, and the calling thread runs the signal handlers and delivers the
events as they arrive, at least every 50 ms. A handler that raises, such as the
`KeyboardInterrupt` of Ctrl+C, or an `on_event` that raises, cancels the walk
and stops its workers, and its exception is raised, whatever the walk
returned: a handler can raise at an event after the walk's last check for
cancellation, such as the end of the `walk` phase, and the walk then returns
a report
([python-bindings.md § Signal handlers during a run](../../python-bindings.md#signal-handlers-during-a-run)).
A cancellation from anywhere else, `progress.cancel()` among them, is
`InterruptedError`.
A `.sift` file that cannot be read is the `OSError` of
[python-bindings.md § Format errors](../../python-bindings.md#format-errors),
a folder that cannot be listed the `OSError` subclass for its kind, a missing
file of the read-only source `FileNotFoundError`, an image that cannot be read
or a file that cannot be written while extracting `OSError`, a panicked worker
`RuntimeError`, and every other error a `ValueError` with the Rust message,
among them invalid feature options, named as `params['key']` as
`build_sift_files` names them.

## Testing

The Rust tests in
[pick_images/tests.rs](../../../crates/sfmtool-core/src/analysis/pick_images/tests.rs)
walk synthetic captures
([tests/capture.rs](../../../crates/sfmtool-core/src/analysis/pick_images/tests/capture.rs)):
a scene of points with random descriptors seen by a pinhole camera along a
path with known motion per frame, with readings set per frame, served by a
source whose workers, the extracting source's pool, write a frame's version 2
`.sift` files only when it is prefetched or waited for, and which records
every wait and prefetch. The walk's tests turn the pilot vote off, so a
sequence with no camera is walked without the local density term; the
pilot's tests leave it at its default. They cover a steady video chosen at
about the target step, whose first step measures the next frame; a change of speed
that the stride follows; a capture that starts still in front of a wall and
far points, whose next frame's rate predicts a step past the last frame and
whose frames far apart read in the band on the far points alone, where every
frame the first step measures lies within twice the farthest measured below
the band before it, the first step lands in the band on the wall near the
start, the walk takes at least 15 frames rather than a few long steps, and
a walk started later in the still stretch lands near the start of the
motion too; a frame blurred against its
neighbours swapped for the sharpest neighbour whose step fits; a frame sharper than every other
frame of the capture but its neighbours, swapped all the same; a uniformly
blurred stretch none of whose frames is swapped against its neighbours,
crossed at the band's spacing; neighbours out of the band or short of the
floor not taken and the candidate kept when none qualifies; a sharp frame
with gradients along one direction kept; a capture whose neighbouring frames
match below the floor, every frame of which is kept with one pair matched
per frame; a capture whose matches fall with the distance, whose steps stop
at the farthest frame that keeps the floor short of the target; stretches
that match nothing, at the start and in the middle, walked one frame at a
time; a rig whose second sensor's images match nothing and whose blur
against its neighbours alone swaps a frame; several sequences walked in turn
and a lone frame; every error variant; a worker's failure on a frame read,
which names the frame; cancellation before and during the run; that a run repeats exactly; that
every step of a steady walk after the first starts at a predicted frame, that
the last prediction before each try of the floor search that falls short of
the floor is the search's own, two frames at most, one of them its next try,
that the walk makes at most one prediction per step and one per try of the
floor search, none of them listing more than five frames, or more than the
source's workers after a step below the floor, so that a run predicts at
most five frames per step and five per try of the floor search, that every
frame of a capture walked frame by frame is predicted, and that a worker
failing on a frame predicted
and never read stops nothing; and that one capture
with a change of speed, a frame swapped for a neighbour, steps stopped at the
floor beyond the next frame and a stretch walked one frame at a time, each
named and checked to happen, gives the same report and the same waits with
prefetching off and on and with one and eight workers. Every
test checks that the frames waited for are the frames the report lists as
read, each once, that those have `.sift` files written in the run, and that
every other frame with files was predicted, as many as
`frames_extracted_unread` counts.

[tests/density.rs](../../../crates/sfmtool-core/src/analysis/pick_images/tests/density.rs)
walks a capture whose camera turns while it moves a little, in front of a
ring of distant points and a ring of near ones: with its camera every step is
measured, each walked with the gain of the median of the last three
measures before it, at a target that is the base over the gain and in its
own band, each step in the band after the first is reached by its first
try, every step after the first but the last is walked with a gain above 1
(near the end of a capture a three-frame step's parallax P90 can sit just
under the 0.2° its measure needs), and the walk
takes over twice the frames it takes without a camera, with no split in the
pairs it matched to decide, and each step's split equal to the one a second
match of its pair with the split set measures. With a maximum gain of 1 it chooses and waits for
what the walk with no camera does, and both report why the term is off; a wall seen while
moving sideways, whose measures never count, chooses with the term on what
it chooses with it off; a camera at twice the frames' size gives the report
of one at their size; a camera of another aspect, and one with a focal of 0,
turn the term off saying why; and a lone frame reports the term. Each step
reports the pair its measure was read from, the step itself at the step gate
up to 1.3 times the reference step and otherwise a reference pair within the
step, or none, at the reference gate, and its measure is that pair's; a
reference pair matched for the measure is matched after the step's own
tries, and every reference pair's split, like the step's, is the one a
second match measures at the focal the search kept. A capture whose near
points keep their appearance over its first 20 frames and after that change
it every 8 frames, so that only a short pair matches them, is walked at a
gain above 2 past frame 45 both from its first frame and from frame 30,
where a walk measuring its own steps stays at a gain of 1: the walk from
frame 30 reads its first step's measure from a reference pair, which finds
the near foreground.
[density/tests.rs](../../../crates/sfmtool-core/src/analysis/pick_images/density/tests.rs)
checks the rule: each condition of the measure at its edge and past it,
under both gates; the pair measured, the step itself up to 1.3 times the
reference step, a matched pair within the reference band, the nearest and
the first on a tie, the frame the step's rate puts there, the step itself at
the reference gate when no frame lies between, and no pair where the step's
own P50 rules it out; the focal search's order, its choice of the smallest P50
among splits with 50 inliers, and when it does not run, at the edges; the
search finding the focal a synthetic turning pair was taken with from a
camera 6%, 9% and 12% off; the median and its bounds, the scaling of a
pinhole and an equidistant fisheye camera and each reason the term is off,
and the term's JSON form.

[tests/pilot.rs](../../../crates/sfmtool-core/src/analysis/pick_images/tests/pilot.rs)
walks the same capture with no camera and the default options, which run
the pilot vote: the vote is on
the first 30 frames the walk with no camera chooses, its pinhole focal is
within 2% of the scene camera's, and the walk then chooses what the walk
given that camera chooses, with steps walked with a gain above 1 and each
step's split equal to the one a second match of its pair measures, those
taken again from the pilot's pairs among them; a camera
given runs no pilot and chooses what it chooses with the pilot off, and a
maximum gain of 1 runs none and chooses and waits for what the walk with no
camera does. A camera moving sideways with no turn gives a pool spread above
0.35, frames that match nothing a vote with no consensus, and two frames no
vote, and each such sequence is walked as with no camera, its reason in the
report. The run with the pilot's camera also checks the times: every figure
finite and not negative, each kind of work on the walk's thread above 0, the
walk's figures adding up to `total_seconds`, which they would pass if two
timers counted one moment, `pilot_vote_seconds` the vote's own, and the
workers' figures; and a source that sleeps 25 ms before each frame, on one
worker and with no prefetch, makes the walk's wait for frames at least the
pilot's extraction and leaves the vote's time below that wait. A pilot of two frames, with no vote,
reports 0 for its vote's time. A run of three sequences, one of eight frames
that match nothing, whose vote reaches no consensus, one given a camera and
one of two frames, opens a `pilot vote` phase inside `walk` for the first and
the third, each ending with its vote's message naming its sequence, and says
nothing of the second; at a maximum gain of 1 the run says nothing of a pilot.
[pilot/tests.rs](../../../crates/sfmtool-core/src/analysis/pick_images/pilot/tests.rs)
checks the outcome at the spread's bound and past it, the camera of each
verdict, the outcome's JSON form, and the vote's message for each outcome and
for a fisheye verdict, confirmed and not.

[source/tests.rs](../../../crates/sfmtool-core/src/analysis/pick_images/source/tests.rs)
checks the extracting source on seoul_bull images, writing the files
`build_sift_files` writes and nothing for files up to date, extracting a
prefetched frame without a wait, naming the frame of an image that cannot be
read and refusing a `sift_path` elsewhere, invalid options and version 1
settings; the read-only source's missing file; and the pool's order (a wait
ahead of prefetched frames, a prefetch replacing the last), a cancelled wait
that stops its workers promptly, a panicking job reported as an error, a
two-image frame cancelled between its images, which reports the file it
wrote, a frame whose work wrote and was then stopped or failed, which the
pool counts as written, and workers stopped as they start, over many rounds,
every one of which stops.

[test_pick_images_walk_rust_bindings.py](../../../tests/rust_bindings/analysis/test_pick_images_walk_rust_bindings.py)
checks the bindings on a synthetic capture whose files are written first and
read, a missing file, the options and the source options and their errors,
a sequence's camera and the term's fields in the report,
the count of frames read and the phase `walk` in the `Progress`'s
collector, a `KeyboardInterrupt` delivered while the walk runs under a
`Progress` with no `on_event`, under one with one and with no `Progress`, a `Progress` cancelled
from `on_event`, the events of a pilot reaching `on_event` on the calling
thread (the phases `walk` and `pilot vote`, the message inside the second,
naming the sequence, and the counts of frames read in order) and the phase
log keeping the message, no pilot phase for a sequence given a camera, a
handler that raises after the walk's last check for cancellation, the exceptions of each
error, the capture classes, and the seoul_bull photographs extracted by the
walk with the settings of a workspace that keeps 512 features an image, every
one of which is kept, whose files
equal `build_sift_files`', and which a second run reads without extracting.

## Non-goals

- Collecting a workspace's frames into sequences, printing the report and
  writing the chosen frames as a named image list, which the
  [`sfm pick-images`](../../cli/image-feature/pick-images-command.md) command
  does. The choices still open are in
  [pick-images-open-questions.md](../../drafts/pick-images-open-questions.md).
- Choosing among photographs by anything but their order. Numbered
  photographs are walked as a sequence like a video's frames, and where
  consecutive photographs match with fewer matches than the floor, every
  one is kept.
- Judging whether a capture can be solved. The walk fits no geometry to the
  matches it decides from and does not ask whether the camera moved enough,
  so a camera that only turned, a scene that moved on its own and a camera
  that moved little but steadily are walked like any other video, and the
  solve that follows finds out. The local density term's split reads only
  how the parallax of a chosen step, or of a reference pair inside it, is
  spread, to set the next target.
- Calibrating the camera. The local density term measures with the camera it
  is given, or with the pilot vote's centred, distortion-free camera, and a
  wrong lens model, or a focal error beyond the focal search's ±12%, reads a
  wrong parallax; the pilot's guards leave the term off where its vote
  disagrees with itself, not where it is wrong. The focal search picks the
  focal each split is measured at and reports it, and changes no camera.
