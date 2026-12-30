# `sfm xform --calibrate-colour-model`

`sfm xform --calibrate-colour-model` fits a reconstruction's colour model
from its own tracks and stores it in the output. The photographs of a
reconstruction are taken at different exposures and white balances, and
through lenses that darken toward the corners, so one piece of surface has
different pixel values in different photographs. The colour model says by
how much: per image an exposure offset and three channel offsets, and per
camera a vignetting curve and a response, how the curve the camera stores
light through differs from the sRGB curve in its highlights, all in stops.
Beside them the step fits, per point with enough views, how the brightness of
its patch varies with the direction it is seen from, its **view-direction
term**.
The step compares the views of each point with one another in the
workspace's photographs, fits those numbers, and prints how many images it
calibrated and how much brightness difference between views the model
leaves unexplained. Nothing else changes: every point, observation, camera
and pose of the input is in the output as it was, and no reading of the
reconstruction uses the model. The model, its calibration and the words
this spec uses (**calibrated**, **joint calibration**, **held-out
leftover**, **leftover in stored levels**, **covered radius**,
**response**, **covered level**, **view-direction term**) are specified in
[core/reconstruction/colour-model.md](../../../core/reconstruction/colour-model.md).

## Command syntax

```
sfm xform <input.sfmr> [<output.sfmr>] --calibrate-colour-model[=images=WHICH] [...]
```

The value is optional.

| Key | Default | Meaning |
|---|---|---|
| `images` | `all` | Which images are fitted. `all` is a joint calibration: every image's record and every camera's vignetting and response are fitted together, and the result replaces the colour model the input held. `uncalibrated` fits only the images the colour model holds as not calibrated, against the records of the last joint calibration, which stay as they are bit for bit, as do the cameras' curves and responses. |

A joint calibration is the default because it is the one that needs nothing
from the input: it fits a reconstruction that was never calibrated as well as
one that was. `images=uncalibrated` is for images added after a calibration,
which are not calibrated, or for images a joint calibration could not
determine.

The calibration runs at its default settings
([colour-model.md](../../../core/reconstruction/colour-model.md#rust-api),
`ColourCalibrationOptions`, or `UncalibratedImageCalibrationOptions` for
`images=uncalibrated`), and none of them is exposed here; a script sets
them through the binding's keywords
([python-bindings.md § "The colour model"](../../../python-bindings.md#the-colour-model)).

Any other key, a malformed token, a repeated key and an `images` value other
than `all` and `uncalibrated` are usage errors before the reconstruction is
loaded:

```
Error: Invalid value for --calibrate-colour-model key 'images': 'some' is not all or uncalibrated
```

The step is `CalibrateColourModelTransform` in
[_colour_model.py](../../../../src/sfmtool/xform/_colour_model.py),
registered in `_TRANSFORM_OPTIONS` in
[_arg_parser.py](../../../../src/sfmtool/xform/_arg_parser.py), whose
`parse_calibrate_colour_model_params` reads the key, and declared as the
`--calibrate-colour-model` Click option in
[xform.py](../../../../src/sfmtool/_commands/xform.py). It calls
`SfmrReconstruction.calibrate_colour_model` for `images=all` and
`SfmrReconstruction.calibrate_uncalibrated_images` for
`images=uncalibrated`, returns the reconstruction the binding gives and
prints the binding's report; it decides nothing itself.

```bash
# Calibrate a reconstruction's colour model
sfm xform in.sfmr out.sfmr --calibrate-colour-model

# Calibrate the images added since, leaving every other record as it is
sfm xform added.sfmr out.sfmr --calibrate-colour-model images=uncalibrated
```

## What it requires

- **An `embedded_patches` reconstruction.** A view is rendered at its
  stored keypoint on the point's patch, which an `embedded_patches`
  reconstruction always holds, so `CalibrateColourModelTransform` sets
  `required_feature_source = "embedded_patches"`, and `xform/_apply.py`
  refuses a `sift_files` reconstruction, whose points have no patch to
  calibrate from, at that step, before any photograph is read, and the
  command writes nothing:

  ```
  Error: Calibrate colour model (every image) requires an embedded_patches reconstruction (this one is sift_files); run `sfm xform --to-embedded-patches` (or `sfm embed-patches`) first.
  ```

- **For `images=uncalibrated`, a joint calibration.** The images are fitted
  against the calibrated records and judged by the held-out leftover of the
  last joint calibration, which the colour model holds only while some image
  is calibrated. A colour model with no calibrated image is refused before
  any photograph is read, with the sentence the binding's
  `calibrate_uncalibrated_images_refusal` gives, which is the refusal of the
  operation itself:

  ```
  Error: --calibrate-colour-model: the colour model has no calibrated image, so there is no joint calibration to calibrate the other images against; calibrate the colour model jointly first
  ```
- **The photographs**, one per image, `workspace_dir / image_name`, read by
  `ImagePyramidSet.read(recon, cache=…)` through the run's photograph cache
  ([xform-command.md § "Photographs"](xform-command.md#photographs)). A
  missing photograph or an unresolvable workspace is a `FileNotFoundError`,
  and a photograph not its camera's size a `ValueError`.

Any other refusal of the binding (a reconstruction whose patch frames do not
agree with its points, for one) is raised as a `ValueError` whose message
starts with `--calibrate-colour-model:`, and the command writes nothing.

## What it writes

The output holds the input's reconstruction with its colour model replaced
by the calibration's result, in the `.sfmr` file's `colour_model/` section
([formats/sfmr-file-format.md § "Colour model"](../../../formats/sfmr-file-format.md#11-colour-model-version-19)):

- **`images=all`**: the fitted model, each camera's response and covered
  level among it, the standard errors of each calibrated image's record,
  each point's view-direction term, and
  a calibration record of this calibration: each image's connected set, the
  points and observations it used, its held-out leftover in stops and in
  stored levels, the figures the terms were fitted under, its options, and the
  colour test read through the fitted
  model from the same photographs: the noise floors, the bar and the
  minimum region that `--clear-inconsistent-colour` at its defaults and the
  masked-plane normal then judge by without reading them again
  ([formats/sfmr-file-format.md § The colour test](../../../formats/sfmr-file-format.md#the-colour-test)).
  A calibration that calibrates no image writes the identity model.
- **`images=uncalibrated`**: the model held, with each newly calibrated
  image's record and standard error added. Every other record, standard
  error, curve and response is the input's bit for bit, nothing is
  recentred, the points' view-direction terms are the input's, and the
  calibration record still describes the last joint calibration: its counts,
  leftover and options are unchanged, and only its connected sets take the
  set each newly calibrated image was fitted in. Where an image was newly
  calibrated, the colour test is read again through the model with its
  record; where none was, the test is the input's.

The section is part of `content_xxh128`, so the output's content hash
differs from the input's whenever the model does.

## Console output

The step prints the calibration's two stages and the two of reading the
colour test as they start and end, each stage's closing note, and then the
summary. On the `seoul_bull_sculpture`
ground truth with no value:

```
  [1/1] Calibrate colour model (every image)
  render tiles...
    ...done (0.0s)
  259 of 280 points used
  fit colour model...
    ...done (0.1s)
  calibrated, 17 of 17 images
  read noise floors...
    ...done (0.1s)
  497520 texel rows
  read null views...
    ...done (0.0s)
  318 near-identical pairs, bars from near_identical_pairs
  Calibrated 17 of 17 images from 259 points and 1235 observations in 4 rounds
  Held-out leftover: R 0.089, G 0.078, B 0.116 stops (common 0.090, chromatic 0.047); R 3.1, G 2.6, B 3.1 stored levels
  View-direction terms: at 179 of 259 points, leftover 0.046 stops with them and 0.058 without
  Vignetting kept: by no camera
  Vignetting not kept: camera 0 (not determined: its curve is not told from none, p 0.126, not under the 0.05 needed)
  Response calibrated: by no camera
  Response not calibrated: camera 0 (not determined: its coefficient is 0.20 standard errors from zero, under the 3 needed)
```

On `dino_dog_toy`'s ground truth, whose camera keeps its response, the
response line reads:

```
  Response calibrated: camera 0 to stored level 236, -0.81 stops there
```

- **The stage lines and their notes** are the calibration's own, reported
  through the `sfmtool.progress.Progress` the step hands the binding and
  printed by `_StageEcho` (in
  [_progress.py](../../../../src/sfmtool/_progress.py)).
- **`Calibrated`** gives the images calibrated of the reconstruction's
  images, the points and observations the fit used, and the rounds the fit
  on every point ran. Where that fit ended on the most rounds allowed
  without meeting its tolerance (the report's `converged` is false), the
  line goes on `, the most allowed, without meeting the tolerance`, as in
  `in 20 rounds, the most allowed, without meeting the tolerance`. Where no
  image is calibrated the line after it says that the colour model is the
  identity model, and no other line follows.
- **`Held-out leftover`** is what the model leaves unexplained per channel,
  in stops (three decimals), with its part common to the three channels and
  its chromatic part, and then per channel in stored levels (one decimal),
  the report's `held_out_leftover_levels_rgb`. The stops are those of the
  model's own decode, so they compare with another file's only where both
  hold the same responses; the stored levels compare with any file's.
- **`View-direction terms`** gives how many of the points the fit used have a
  view-direction term, and the standard deviation of a view's brightness about
  its point's level and term, and about its level alone, in stops: the report's
  `view_direction_term`, its `point_count`, `leftover_stops` and
  `leftover_without_term_stops`. It says `at no point` where no point has one.
  Unlike the held-out leftover, neither holds the noise of reading a view.
- **`Vignetting kept`** names each camera that keeps a curve and the
  covered radius past which the curve is held, in units of the
  centre-to-corner distance, or says `by no camera`.
- **`Vignetting not kept`**, printed only where some camera with data keeps
  no curve (a camera whose reason is `no_data` is not named), names each
  such camera with why, as the report's `camera_vignetting_reasons` gives
  it (the core's `VignettingNotKeptReason`,
  [colour-model.md § "What is kept"](../../../core/reconstruction/colour-model.md#what-is-kept)),
  joined by `, `: `not converged: a fit of its curve did not meet the
  tolerance in the rounds allowed` for `not_converged`; and `not
  determined: its curve is not told from none, p P, not under the N
  needed` for `not_determined`, `P` its `p` with three decimals and `N` its
  `max_p`, 0.05, or, where its standard errors are infinite, `not
  determined: its views are in fewer than four groups of photographs, too
  few to tell a curve from none`. On the demo scene, whose photographs
  have no vignetting, the line reads `Vignetting not kept: camera 0 (not
  determined: its curve is not told from none, p 0.078, not under the 0.05
  needed)`. The step formats the reason and works out none of it.
- **`Response calibrated`** names each camera whose response is
  calibrated, as `camera K to stored level M, W stops there`: its covered
  level `M`, rounded to a whole stored level, and its response's value
  there, `W` (`log2 w` at `M`, two decimals), from the report's
  `camera_response_covered_levels` and
  `camera_response_log2_gains_at_covered_levels`;
  several are joined by `, `. With none it says `by no camera`.
- **`Response not calibrated`**, printed only where some camera with data
  for a response is left not calibrated (a camera whose reason is
  `no_data` is not named), names each such camera with why, as the report's
  `camera_response_reasons` gives it (the core's
  `UncalibratedResponseReason`,
  [colour-model.md § "What is kept"](../../../core/reconstruction/colour-model.md#what-is-kept)),
  joined by `, `:
  `not converged: a fit of its response did not meet the tolerance in the
  rounds allowed` for `not_converged`; `not increasing: the curve of a fit
  of its response is not strictly increasing, so two stored levels would
  stand for one light` for `not_increasing`; `not better: held-out
  leftover W stored levels with the response, not below V without` for
  `not_better`, `W` its `levels_with` and `V` its `levels_without` with two
  decimals, the camera's held-out leftover in stored levels with its three
  channels taken together; and `not determined: its coefficient is Z standard
  errors from zero, under the N needed` for `not_determined`, `Z` its `z`
  with two decimals and `N` its `min_z`, 3, or, where its standard error is
  infinite, `not determined: its views are in fewer than three groups of
  photographs, too few for a standard error`.
  The step formats the reason and works out none of it.
- **`Left not calibrated`**, printed only where there are such images,
  names the images the data do not determine, the first ten and the rest as
  a count.

With `images=uncalibrated` the stages are `render tiles` and `fit colour
records`, and the summary, on the same ground truth calibrated and then with
image 2's record reset to not calibrated:

```
  [1/1] Calibrate colour model (the images not calibrated)
  render tiles...
    ...done (0.0s)
  100 of 280 points used
  fit colour records...
    ...done (0.0s)
  1 newly calibrated, 0 left not calibrated
  Calibrated 1 of 1 image that was not calibrated, against the leftover 0.090 common and 0.048 chromatic stops; 16 were calibrated already
  Newly calibrated: seoul_bull_sculpture_03.jpg (100 views)
```

The summary has no response line: the responses are held as they are, and
every view is read through them.

- **`Calibrated`** gives the images newly calibrated of those that were not
  calibrated, the held-out leftover of the last joint calibration they were
  judged against, its part common to the channels and its chromatic part,
  and the images calibrated already. Where every image is
  calibrated already, the one line is `Every one of the N images is
  calibrated already`, or `The one image is calibrated already`.
- **`Newly calibrated`** names each newly calibrated image with the views
  its record was fitted on.
- **`Left not calibrated`** names each image that stays not calibrated with
  why, as the report's `not_calibrated_reasons` gives it (the core's
  `UncalibratedImageReason`,
  [colour-model.md § "Which records are kept"](../../../core/reconstruction/colour-model.md#which-records-are-kept)):
  `no view that can be compared with calibrated views` for
  `no_comparable_view`, where no record was fitted, since no point the
  image sees has enough calibrated views of one connected set with enough
  texels they all see; or `standard error S stops of its P, not below L`
  for `standard_error`, where its record was fitted and the standard error
  `S` of its part `P`, `exposure offset` or `channel offsets`, is not below
  that part's leftover `L`, the common or the chromatic one, the part where
  it is furthest above it. The step formats the reason and works out none of it.

Each sentence reads for one and for many: `1 image`, `1 view`, `1 round`
and `1 was calibrated already` beside `17 images`, `100 views`, `3 rounds`
and `16 were calibrated already`.

Both list lines name the first ten images and give the rest as a count.

## Progress and Ctrl-C

While a stage runs, `_StageEcho` prints every 5 s how far its count of
points has got. Ctrl-C stops the run: the binding runs Python's signal
handlers every 50 ms while it waits, the `KeyboardInterrupt` they raise ends
the step, and `sfm xform` prints `Aborted!`, exits with status 1 and writes
no output.

## Testing

[tests/xform/test_colour_model.py](../../../../tests/xform/test_colour_model.py)
runs on a copy of the seoul_bull ground truth and its photographs under a
temporary directory, with one joint calibration shared by the module. It
checks the option's key and its usage errors; that the calibrated file is
version 22 with every image calibrated and a colour test stored at the
defaults of clearing inconsistent colour, and verifies, and that the summary's
counts, leftover in stops and in stored levels, covered radius and response
lines are the file's; that an image whose
record is reset is calibrated again by `images=uncalibrated`, the summary
naming it with its views, and that every other record, standard error,
curve and response and the record's counts and leftover are kept bit for
bit; the summary's lines for images left not calibrated, for vignetting
kept and not kept and for responses
calibrated and not calibrated, for given reports, each reason among them
and an infinite standard error, the line of the rounds for a fit that did
not converge, and each sentence for one and for many; that a model given a
calibrated response by hand is dropped with the response counted; and that
`images=uncalibrated` on a model with no calibrated image, with the
binding's sentence, and a `sift_files` reconstruction are refused with
nothing written.
