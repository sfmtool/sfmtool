# `sfm xform --drop-colour-model`

`sfm xform --drop-colour-model` removes what a calibration fitted from a
reconstruction's colour model. The colour model says, per image, how much
brighter the photograph is than the others overall and in each colour
channel, and per camera how its lens darkens toward the corners and its
response, how the curve it stores light through differs from the sRGB curve
([core/reconstruction/colour-model.md](../../../core/reconstruction/colour-model.md)).
The step resets it to the **identity model**, the model of a reconstruction
nothing was fitted for: every image not calibrated, no camera with a
vignetting curve or a response, and no calibration record. It changes nothing else, and
reads no file. A later `--calibrate-colour-model` fits a new model from
nothing
([calibrate-colour-model-command.md](calibrate-colour-model-command.md)).

## Command syntax

```
sfm xform <input.sfmr> [<output.sfmr>] --drop-colour-model [...]
```

The option takes no value. The step is `DropColourModelTransform` in
[_colour_model.py](../../../../src/sfmtool/xform/_colour_model.py),
registered in `_TRANSFORM_OPTIONS` in
[_arg_parser.py](../../../../src/sfmtool/xform/_arg_parser.py) and declared
as the `--drop-colour-model` Click option in
[xform.py](../../../../src/sfmtool/_commands/xform.py). It calls
`SfmrReconstruction.drop_colour_model` and prints the counts it returns.

```bash
# Drop a colour model and calibrate a new one jointly in one command
sfm xform in.sfmr out.sfmr --drop-colour-model --calibrate-colour-model
```

A joint calibration replaces the model whatever it held, so the drop is not
needed before one; the two chain as any two steps do.

## What it writes

The output holds the input's reconstruction with the identity model in the
`.sfmr` file's `colour_model/` section
([formats/sfmr-file-format.md § "Colour model"](../../../formats/sfmr-file-format.md#11-colour-model-version-19)):
every exposure and channel offset `0`, every standard error `NaN`, every
camera's coefficients and covered radius `0`, every camera's response
coefficient and covered level `0` and its response not calibrated, and the
calibration record's
state `not_calibrated` with no figures. A file read from it applies no
correction to any photograph.

## Console output

The step prints how many images were calibrated, how many cameras had a
curve and how many had a calibrated response before the drop. On the
`seoul_bull_sculpture` ground truth after `--calibrate-colour-model`, whose
camera keeps no response:

```
  [1/1] Drop colour model
  Dropped the colour model: 17 of 17 images were calibrated, 1 of 1 camera had a vignetting curve and 0 had a calibrated response
```

The three counts are the `dropped` dict `SfmrReconstruction.drop_colour_model`
returns beside the reconstruction: the images the model held as calibrated
(`calibrated_images`), the cameras that had a curve, coefficients that are
not all `0` and a covered radius past the centre
(`cameras_with_vignetting`), and the cameras whose response was calibrated
(`cameras_with_response`). The sentence reads for one and for many
(`1 of 1 image was calibrated`, `17 of 17 images were calibrated`,
`0 of 2 cameras had a vignetting curve and 1 had a calibrated response`).

As the other drop steps are, it is a no-op, with the line `No colour model
to drop`, on a reconstruction that holds the identity model, and its output
is then the input's reconstruction as it was.

## Testing

[tests/xform/test_colour_model.py](../../../../tests/xform/test_colour_model.py)
drops the model of a calibrated copy of the seoul_bull ground truth, checks
the summary's counts and that the file read back holds the identity model
with no calibration record, and checks that a second drop prints `No colour
model to drop`. A copy of that calibrated file given a calibrated response
by hand is dropped too, with the camera counted as having had a calibrated
response and the response not calibrated after it. It also checks that `sfm xform --help` lists both colour
model options with their first sentences.
