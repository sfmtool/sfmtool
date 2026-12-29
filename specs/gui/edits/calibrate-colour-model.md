# Calibrate Colour Model

Two actions on a reconstruction's row in the Scene Graph that calibrate the
reconstruction's **colour model**: per image an exposure offset and three
channel offsets, per camera a radial vignetting curve and a **response**,
fitted from the colours each point's patch has in the photographs that see
it. `Calibrate Colour Model` is the **joint calibration**: every image's
record and every camera's vignetting and response fitted together,
replacing the model the reconstruction holds. `Calibrate Images Not
Calibrated` fits only the images the model holds as **not calibrated**,
such as images added since the last joint calibration, each against the
calibrated images that see the same points, and keeps every calibrated
record and every camera's vignetting and response as they are. The first is the op
`calibrate_colour_model` of [../../ops.md](../../ops.md#the-ops), whose entry opens a
dialog of its settings. Each runs on
a worker thread, can be cancelled, and installs its answer as the node's
next **version**, which an undo steps back out of. No point, camera or lens
moves.

Related specs:
[../../core/reconstruction/colour-model.md](../../core/reconstruction/colour-model.md)
(the model, the two calibrations, what the reconstruction stores and the
operations underneath),
[drop-colour-model.md](drop-colour-model.md) (the entry below them, which
resets the model to the identity model),
[calibrate-colour-model-command.md](../../cli/reconstruction/xform/calibrate-colour-model-command.md)
(the same two calibrations from `sfm xform`),
[../../drafts/image-photometric-model.md](../../drafts/image-photometric-model.md)
(the stages after this one),
[../track-view.md](../track-view.md) § "Colour Correction" (the box that
draws each row's tile through the model),
[../scene-graph.md](../scene-graph.md) (the reconstruction row's menu),
[../background-tasks.md](../background-tasks.md) (the worker),
[../mcp-server.md](../mcp-server.md) § "`calibrate_colour_model` /
`calibrate_uncalibrated_images` / `drop_colour_model`" (the wire),
[README.md](README.md) (the other edit families).

---

## Purpose

A reconstruction's photographs differ in exposure and colour balance, and a
camera darkens toward its corners. The colour model says by how much, so that
later stages can compare two views of a surface as they are. Calibrating it
reads every photograph the points observe and takes a few seconds, so a
person needs it as an action on the reconstruction they have open, and needs
to see what it measured: how many images it calibrated and the held-out
leftover, what the model leaves unexplained. Track View's *Colour
Correction* box draws each row's tile through the model, so a person can
judge a calibration by eye ([../track-view.md](../track-view.md) § "Colour
Correction"); no reading, score or mask is taken through it. These entries
fill the model in and say what it holds.

---

## Invocation

Right-click a reconstruction's row in the Scene Graph and choose `Calibrate
Colour Model...` or `Calibrate Images Not Calibrated`. They sit directly under
`Drop Patch Surfaces`, with `Drop Colour Model` under them, and the three are
also the context menu of the reconstruction's Colour Model row, laid out by the
same code: like the patch
surface pair above them, the three replace a part the reconstruction holds as
one version, here its colour model, and the drop is the way back. Each acts
on the node the menu was opened on, not on the selection.

`Calibrate Colour Model...` is the entry `show_op_entry` draws for an op, so its
name and hover text are the op's. It opens the op's settings dialog
([The settings dialog](#the-settings-dialog)), and its hover text is:

> Fit every image's exposure and colour balance and every camera's vignetting
> and response from the colours that the points' patches have in each
> photograph, and replace the colour model with the result. An image that the
> data do not determine is left not calibrated, and where that is every image the
> model is the identity model. Points at infinity take part. No point is moved
> or removed. Opens its settings first. Runs on a worker thread, as one version,
> and can be cancelled; Undo (Ctrl+Z) takes the version back.

`Calibrate Images Not Calibrated` runs at once. The panel reports it as
`SceneGraphResponse::calibrate_images_not_calibrated`, and `dock.rs` answers with
`AppState::start_calibrate_images_not_calibrated`. Its hover text is:

> Fit the exposure and colour balance of each image that is not calibrated
> against the calibrated images that see the same points, as one version.
> Every calibrated image and every camera's vignetting and response stay as
> they are. Reads
> every photograph the points observe. Runs on a worker thread and can be
> cancelled; Undo (Ctrl+Z) puts the colour model back.

`Calibrate Colour Model...` is greyed, with the reason as hover text, by
`op_refusal` ([`run_op.rs`](../../../crates/sfm-explorer/src/state/edits/run_op.rs)),
which the dialog, the wire's tool and the start of the run also ask: the sentence
of a busy node or of an open camera model proposal, and then what the op's check
refuses, core's `calibrate_colour_model_preconditions`, in core's words:

- the observations carry no inline keypoint (a `sift_files` reconstruction):
  *"The reconstruction's observations are .sift feature indexes with no inline
  keypoints to render at, so convert it to embedded patches first."*;
- the points carry no patch frame: *"The points carry no patch frame, so there is
  no patch to compare in the images that see it."*;
- no image carries a pose: *"No image of this reconstruction carries a pose."*;
- an observation names an image that the reconstruction does not have, which no
  file read here holds.

`Calibrate Images Not Calibrated` is greyed by
`state::edits::calibrate_images_not_calibrated_refusal`
([`colour_model.rs`](../../../crates/sfm-explorer/src/state/edits/colour_model.rs)),
which the menu entry, the wire's tool and the operation itself all ask. Its first
reasons are those of [refit-all-points.md](refit-all-points.md), asked through
the same function, `whole_value_bench_refusal`, in sentences that name a
calibration's work:

1. an operation is already running on the node (the busy sentence);
2. a camera model proposal is open on the node (*"Apply or cancel the camera
   model proposal first."*);
3. the observations carry no inline keypoint (a `sift_files` reconstruction):
   *"This reconstruction's observations are .sift feature indexes with no
   inline keypoints, and a colour calibration renders each observation at its
   keypoint. Convert to Embedded Patches first."*;
4. the points carry no patch frame: *"This reconstruction's points carry no
   patch frame, and a colour calibration renders each point's patch in every
   image that sees it."*;
5. no image carries a pose;
6. the colour model has no calibrated image, so there is no joint calibration
   to calibrate the others against. The sentence is the core's own refusal,
   `SfmrReconstruction::can_calibrate_uncalibrated_images`, made a sentence:
   *"The colour model has no calibrated image, so there is no joint
   calibration to calibrate the other images against; calibrate the colour
   model jointly first."*;
7. every image is calibrated already: *"Every one of the 17 images of
   seoul_bull is calibrated already."*, or *"The one image of ‹label› is
   calibrated already."*.

Whether every photograph can be read is not asked by the gates: that reads
files, and the menu asks the gates every frame it is open. The run fails on the worker
instead, as a failed entry.

Over MCP the same actions are `calibrate_colour_model` and
`calibrate_uncalibrated_images`, which defer to the worker and come back with
the version. The first takes the settings of the dialog as arguments.

### The settings dialog

`Calibrate Colour Model...` opens the dialog of an op
([../property-sheet.md](../property-sheet.md#the-dialog-of-an-op)): the property
sheet of the op's params, core's `ColourCalibrationOptions`, at their defaults the
first time, and a `Run` that starts the op at the settings made.

| Setting | Row | Default | Range |
|---|---|---|---|
| `min_observations` | Min observations | 3 | 2 or more |
| `min_texels` | Min texels | 20 | 1 or more |
| `trim_share` | Trim share | 0.8 | above 0, up to 1 |
| `max_rounds` | Max rounds | 20 | 1 or more |
| `tolerance_stops` | Tolerance | 0.003 stops | 0 or more |
| `sampler` | Sampler | per view, with its threshold | per view, or one sampler for every view |

The sampler that is chosen per view has a setting of its own, the threshold it chooses
by. The six are the options that `SfmrReconstruction.calibrate_colour_model` takes in
Python, where `sampler` is a name and the threshold stays at its default. The
`left_out_views` of that method, a flag per observation, is no option of the calibration
and no setting of the op. What each does is in
[../../core/reconstruction/colour-model.md](../../core/reconstruction/colour-model.md).
A trim share of 0 is in the row's range, which has an inclusive start, and is
refused by core's check at the row, before `Run`.

---

## Mechanism

The two run through different code.

**Calibrate Colour Model** is an op of `sfmtool-ops`
([`calibrate_colour_model.rs`](../../../crates/sfmtool-ops/src/calibrate_colour_model.rs)),
which `AppState::start_op` runs as it runs every op
([../../ops.md](../../ops.md#the-surfaces)). Its task, `Calibrate colour model`, is
cancellable, in the slow queue, writes an `Edit` row and locks its node. The run reads
the photographs of the images that some live point observes, folds the overlay in where
it is not empty, and calls `SfmrReconstruction::calibrate_colour_model`; the op's
description is in [../../ops.md § "The ops"](../../ops.md#the-ops).

**Calibrate Images Not Calibrated** is `Operation::CALIBRATE_IMAGES_NOT_CALIBRATED`
(`Calibrate images not calibrated`), cancellable, `Kind::Edit`, in the slow queue and locking
its node. It is started by `AppState::start_calibrate_images_not_calibrated`
with the
job `AppState::calibrate_images_not_calibrated_job`, in
[`colour_model.rs`](../../../crates/sfm-explorer/src/state/edits/colour_model.rs).
On the GUI thread the job asks the gate, clones the value at the cursor, and
builds a `ViewSources` naming every image some live point observes, as Refit
All Points does. Nothing is read there. On the worker it:

1. **decodes the photographs** through `ViewSources::decode`, in a `decode
   images` phase. A photograph that cannot be read **fails the run** with
   *"Cannot read <image>."*, as one that is not its camera's size does with the
   two sizes, and no version is pushed, as `sfm xform` refuses
   it: a model fitted with one photograph silently left out would leave its
   image not calibrated for a reason the entry does not give;
2. **folds the overlay in** where it is not empty, in a `materialise` phase;
3. calls `SfmrReconstruction::calibrate_uncalibrated_images` on that value with
   `ColourCalibrationOptions::default()`, the views (`ReadViews::available_views`:
   one per image, `None` for an image no point observes, which is then not
   calibrated, as it is with its photograph) and a region pool made for the
   call.
   Its phases (`render tiles`, then `fit colour
   records`) nest under the operation's, and a `read regions` phase after
   them notes how the reads reached their pixels.

In both runs the bar splits 1 : 9 between the decode and the rest, the phases are the
same but for `fit colour model` in the joint calibration, and a photograph that cannot
be read fails the run in the same sentence. The cancel flag is read
in front of the decode, between the photographs, after the decode, and by the
core operation through the render of the tiles and between its fits. A
cancelled run pushes no version.

No point moves, so the map of either run is the identity after the fold, as for the patch
surface pair.

**A run that leaves the colour model as it was.** A joint calibration run a second time on
the same photographs finds the same model, also after a save and a reopening of the file:
the model and the view-direction terms are compared as a file stores them, the terms'
coefficients as `float16`. It pushes a version that holds the same
reconstruction, as every finished run of an op does, and its label and its
entry both say so: the label is the short one and then *"; the colour model is
unchanged"*, as in `Calibrated the colour model of seoul_bull: 17 of 17 images,
held-out leftover R 0.089, G 0.078, B 0.116 stops; the colour model is unchanged`, and
the entry's sentence ends in the same clause. After it both have *"; pending edits
merged"* where the node had some. A calibration of the images not calibrated that
calibrated none of them answers with `Finished::NoChange`: it pushes no version, and its
entry says so.

---

## The version

| | Calibrate Colour Model | Calibrate Images Not Calibrated |
|---|---|---|
| Version label | `Calibrated the colour model of seoul_bull: 17 of 17 images, held-out leftover R 0.089, G 0.078, B 0.116 stops` | `Calibrated 2 images of seoul_bull that were not calibrated` |
| Entry | that label, then the leftover in stored levels, the points, observations and rounds, the points with a view-direction term, the response of each camera, then the serials | that label, then the leftover the records were judged against, the images left not calibrated with their reasons and the images calibrated already, then the serials |

One version, a bulk edit with a new base and an empty overlay, pushed by the
frame that polls the finished task. No point moves and no index changes, so
the selection stays where it is and the bench is carried along.

**The values** of the joint calibration, the report `ColourCalibration` without the
model and the points' terms, are kept with its version for the session, as those of every
op's run are ([../../ops.md](../../ops.md#the-surfaces)). Among them are values per image,
such as the standard errors of its record, and per camera, such as why its vignetting was
not kept, which `get_op_values` reads over MCP.

**The joint calibration's label** carries the images it calibrated of the
reconstruction's images and the held-out leftover per channel, as the draft
proposed, so the Edit History panel says what each calibration measured. Where
no image was calibrated it reads `Calibrated the colour model of seoul_bull:
no image calibrated`, with `; the colour model is unchanged` after it where the node held
the identity model already. The label stays in stops, the figure the records are
judged by. The entry adds the held-out leftover in stored levels, the figure
that compares across files, then what it was fitted from, then the points
with a view-direction term, then each
camera's vignetting and response as the `Vignetting kept`, `Vignetting not
kept`, `Response calibrated` and `Response not calibrated` lines of
`sfm xform --calibrate-colour-model`'s summary give them
([calibrate-colour-model-command.md § "Console output"](../../cli/reconstruction/xform/calibrate-colour-model-command.md#console-output)),
each starting with a lower-case letter after a semicolon, and, where some
image was left not calibrated, how many. On `seoul_bull_sculpture`'s first
ground truth, whose camera's response is not calibrated:

```text
Calibrated the colour model of seoul_bull: 17 of 17 images, held-out leftover
R 0.089, G 0.078, B 0.116 stops and R 3.1, G 2.6, B 3.1 stored levels, from
259 points and 1235 observations in 4 rounds; view-direction terms: at 179 of
259 points, leftover 0.046 stops with them and 0.058 without; vignetting kept:
by no camera; vignetting not kept: camera 0 (not determined: its curve is not
told from none, p 0.126, not under the 0.05 needed); response calibrated: by no
camera; response not calibrated: camera 0 (not determined: its coefficient is
0.20 standard errors from zero, under the 3 needed) (v3 → v4)
```

Where the fit on every point ended on the most rounds allowed without
meeting its tolerance (the report's `converged` is false), the rounds read
as the summary's line reads them: `… in 20 rounds, the most allowed,
without meeting the tolerance; view-direction terms: …`.

The clause `view-direction terms: at …` gives how many of the points the fit
used have a view-direction term, and the spread of a view's brightness about
its point with the terms and without them, from the report's
`view_direction_term`
([core/reconstruction/colour-model.md § The view-direction terms in the fit](../../core/reconstruction/colour-model.md#the-view-direction-terms-in-the-fit)).
It reads `view-direction terms: at no point` where no point has one.

The clause `vignetting kept: camera 0 to radius 0.83` names each camera that
keeps a curve with its covered radius, joined by commas, or reads
`vignetting kept: by no camera`. `vignetting not kept: …` is written only
where some camera with data keeps no curve, and gives each such camera with
its reason in the summary's words: `not converged: a fit of its curve did
not meet the tolerance in the rounds allowed`, or `not determined: its
curve is not told from none, p 0.078, not under the 0.05 needed` (or, where
the standard errors are infinite, `not determined: its views are in fewer
than four groups of photographs, too few to tell a curve from none`). The
reasons are the report's `camera_vignetting_reasons`
(`VignettingNotKeptReason`), read by one match over every reason.

With images left not calibrated the entry ends `…; 2 images left not
calibrated (v3 → v4)`, and on a camera that keeps its response the clause
reads `response calibrated: camera 0 to stored level 236, -0.81 stops
there`, with the cameras that keep theirs joined by commas, as the
summary's line joins them. `response not calibrated: …` is written only
where some camera with data for a response is left not calibrated, as the
summary's line is, and gives each such camera with its reason in the
summary's words: `not converged: a fit of its response did not meet the
tolerance in the rounds allowed`, `not increasing: the curve of a fit of
its response is not strictly increasing, so two stored levels would stand
for one light`, `not better: …` as above, or `not determined: its
coefficient is 2.54 standard errors from zero, under the 3 needed` (or,
where the standard error is infinite, `not determined: its views are in
fewer than three groups of photographs, too few for a standard error`). The reasons are
the report's `camera_response_reasons` (`UncalibratedResponseReason`), read
by one match over every reason, as the image reasons below are. The figures are formatted from the
`ColourCalibration` report, the `log2 w` at the covered level by
`CameraResponse::log2_gain`. Where
no image was calibrated the entry reads *"…: no image calibrated, from 0
points and 0 observations in 0 rounds; the colour model is the identity
model"*, with no leftover and no response. The op's `text` writes the label
and the sentence.

**The calibration of the images not calibrated** is labelled with how many it
calibrated, `Calibrated 1 image of seoul_bull that was not calibrated`, or
`Calibrated no image of seoul_bull`. Its entry counts the images, each count
of zero left out:

```text
Calibrated 2 images of seoul_bull that were not calibrated: judged against the
held-out leftover 0.090 common and 0.048 chromatic stops, 3 images left not
calibrated (1 with no view that can be compared with calibrated views, 2 whose
record's standard error is not below the held-out leftover), 12 images
calibrated already (v4 → v5)
```

The reasons are the report's `not_calibrated_reasons`
(`UncalibratedImageReason`), counted by one match over every reason, so a
reason added to the core does not compile until the entry has words for it.

Every count reads correctly for one and for many (`1 image`, `2 images`, `1
point`, `1 round`, `that was`, `that were`). A calibration of the images not calibrated
that pushes no version
writes the same sentence with *"; the colour model is unchanged"* after it.

**Undo** (Ctrl+Z) steps back to the version before, which holds the colour
model the node held before, every record, standard error, curve and
calibration record bit for bit; Redo steps forward again.

A **cancelled** run pushes no version and writes one failed entry, `Calibrate
colour model of seoul_bull cancelled` or `Calibrate images not calibrated of
seoul_bull cancelled`. A **refusal**, from the gate or on the worker, pushes no
version and writes one failed entry beginning `Calibrate colour model of
seoul_bull refused:` or `Calibrate images not calibrated of seoul_bull
refused:`.

---

## Where the model's state is shown

- **`Drop Colour Model`'s hover text** ends with what the model holds,
  `state::edits::colour_model_state`: *"17 of 17 images are calibrated; the
  last joint calibration's held-out leftover is R 0.089, G 0.078, B 0.116
  stops; cameras with a calibrated response: 0 of 1."*, or *"No image is
  calibrated."*, which reads *"No image is calibrated; cameras with a
  calibrated response: 1 of 1."* where some camera's response is
  calibrated. On a node that holds the identity model the entry is greyed
  saying so
  ([drop-colour-model.md](drop-colour-model.md)), so the entry is where a
  person reads the model's state, as the patch surface pair shows which mode
  a node is in.
- **The Scene tree's Colour Model row** counts the calibrated images and gives
  the largest channel's held-out leftover, and its menu holds the three entries
  ([../scene-graph.md](../scene-graph.md#tree-rows)).
- **The Colour Model panel** lists each image's offsets and standard errors,
  with histograms, plots each camera's vignetting and response, and shows a
  histogram of the points' view-direction terms
  ([../colour-model-panel.md](../colour-model-panel.md)).
- **The Image Browser's tooltip** ends an image's third line with `, colour
  calibrated` for an image the model holds as calibrated
  ([../multi-panel-image-browser.md](../multi-panel-image-browser.md)
  § "Image Browser").
- **Over MCP**, `get_scene`'s `colour_model` gives `calibrated_images`,
  `cameras_with_response`, the cameras whose response is calibrated, and the
  last joint calibration's `held_out_leftover_stops_rgb`, `null` where no
  image is calibrated, and `get_camera_image`'s `colour_calibrated` says
  whether one image is.

---

## Testing

The core operations' tests are
[../../core/reconstruction/colour-model.md](../../core/reconstruction/colour-model.md)
§ "Testing"; what is tested here is the wrapping, in
[`colour_model/tests.rs`](../../../crates/sfm-explorer/src/state/edits/colour_model/tests.rs)
where no other file is named, on the demo scene with each of its five photographs given
its own exposure, so a calibration has something to find. The op itself is tested in
[`sfmtool-ops/tests/calibrate_colour_model_ops.rs`](../../../crates/sfmtool-ops/tests/calibrate_colour_model_ops.rs)
([../../ops.md § "Testing"](../../ops.md#testing)).

- **The joint calibration** pushes one version whose label carries `5 of 5
  images` and the leftover the stored record holds, whose entry carries the
  leftover in stored levels, the points, observations and rounds, the
  response clause and the serials, and whose model makes the
  brightest photograph brighter than the darkest; no point moves; undo gives
  back the identity model and redo the calibrated one, bit for bit; a second
  run pushes a version that holds the same model, whose short label and whose entry
  say that it is unchanged.
- **The calibration of the images not calibrated**, with two images reset on
  a calibrated value, pushes one version labelled `Calibrated 2 images of demo
  that were not calibrated` that calibrates both and keeps every other record,
  the vignetting and the responses; undo and redo restore each model bit for
  bit, the responses included.
- **A photograph that cannot be read** fails the run, naming the image, and
  pushes no version.
- **The refusals**: on the identity model the calibration of the images not
  calibrated is refused in the core's sentence, and on a model with every
  image calibrated in its own; on a node with no patch frames both are
  refused; a refused start logs a failure and pushes nothing.
- **The settings dialog**
  ([`op_settings_prompt/tests/calibrate_colour_model.rs`](../../../crates/sfm-explorer/src/op_settings_prompt/tests/calibrate_colour_model.rs)):
  a row for each setting with its default and unit; `Run` at one round, which the entry
  says did not meet the tolerance; and a trim share of 0 refused at its row.
- **The words**, over reports made without a run: the joint calibration's
  label and sentence, in the op's tests, for one image, for many, with one and with
  several left not calibrated and with none calibrated, with a response calibrated, with none,
  and with a response left not calibrated for each reason that names one
  and for an infinite standard error, for one camera and for several, a
  camera with no data left out; with a vignetting curve kept, with none,
  and with a curve not kept for each reason that names one and for
  infinite standard errors, for one camera and for several, a camera with
  no data left out; the rounds of a fit that did not converge;
  the model's state sentence with and without a calibrated response; the
  other calibration's entry for one, for many, with each reason and with
  none calibrated.
- **The Scene tree entries**
  ([`scene_graph/tests.rs`](../../../crates/sfm-explorer/src/scene_graph/tests.rs))
  are drawn directly under `Drop Patch Surfaces` in order and follow the model:
  on the identity model only the joint calibration is live, which opens its dialog, on a
  calibrated model the other is dead and the drop live with the model's state in its
  hover text, and on a node with no patch frames all three are dead.
- **The operations are cancellable**, held to the claim by the test that
  cancels every operation declaring so
  ([`background/tests.rs`](../../../crates/sfm-explorer/src/background/tests.rs)),
  which also holds their queue and lock to
  [../background-tasks.md](../background-tasks.md)'s table.
- **The wire**
  ([`mcp/tests/edit.rs`](../../../crates/sfm-explorer/src/mcp/tests/edit.rs)):
  each tool defers to the worker and comes back with the version and its
  report, `get_scene`'s `colour_model`, its `cameras_with_response`
  included, and `get_camera_image`'s `colour_calibrated` follow each, and
  each is refused at once in the greyed
  entry's sentence; a second joint calibration answers `changed: false`; every tool
  requires its `reconstruction_label`. `get_op_values` reads the joint calibration's
  records of images, one of them after a deletion moved it, and of cameras
  ([`mcp/tests/op_values.rs`](../../../crates/sfm-explorer/src/mcp/tests/op_values.rs)).
- **The Image Browser's tooltip** says `colour calibrated` for a calibrated
  image and nothing of colour for one that is not
  ([`image_browser/tests.rs`](../../../crates/sfm-explorer/src/image_browser/tests.rs)).
- **`ui_basic`** lists the three entries in the reconstruction row's menu, the
  joint calibration live and the other two greyed on the demo scene.

---

## Non-goals

- **Settings of the calibration of the images not calibrated.** It runs at
  `ColourCalibrationOptions::default()`, and its wire tool takes none.
- **Going ahead without a photograph.** A photograph that cannot be read fails
  the run rather than leaving its image out.
- **Reading through the model.** No reading, score or mask is taken through
  it; the one place the viewer applies it is Track View's *Colour
  Correction* box, which changes only what is drawn
  ([../track-view.md](../track-view.md) § "Colour Correction"). Readings
  through the model are the later stages of
  [../../drafts/image-photometric-model.md](../../drafts/image-photometric-model.md).
