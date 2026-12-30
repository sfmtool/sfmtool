# Drop Colour Model

An action on a reconstruction's row in the Scene Graph that resets the
reconstruction's colour model to the **identity model**: every image not
calibrated, every camera without a vignetting curve and with the identity
response, and no calibration record. It reads no file, runs on a worker
thread, and installs the answer as the node's next **version**, which an undo
steps back out of. No point, camera or lens moves.

Related specs:
[../../core/reconstruction/colour-model.md](../../core/reconstruction/colour-model.md)
§ "Calibrating, storing and dropping the model" (the operation underneath,
`SfmrReconstruction::drop_colour_model`),
[calibrate-colour-model.md](calibrate-colour-model.md) (the two entries above
it, which fill the model in),
[drop-colour-model-command.md](../../cli/reconstruction/xform/drop-colour-model-command.md)
(the same drop from `sfm xform`),
[../scene-graph.md](../scene-graph.md) (the reconstruction row's menu),
[../background-tasks.md](../background-tasks.md) (the worker),
[../mcp-server.md](../mcp-server.md) § "`calibrate_colour_model` /
`calibrate_uncalibrated_images` / `drop_colour_model`" (the wire),
[README.md](README.md) (the other edit families).

---

## Purpose

A calibration can be wrong for a reason a person finds by looking, and a
reconstruction whose cameras or photographs were replaced keeps a model that
no longer describes them. The drop is the way back to a reconstruction that
claims nothing about its colours, as `Drop Patch Surfaces` is the way out of
patch surfaces. Undo takes the model back.

---

## Invocation

Right-click a reconstruction's row in the Scene Graph and choose `Drop Colour
Model`, directly under `Calibrate Images Not Calibrated...`. It acts on the node
the menu was opened on, so the panel reports the node and the op in
`SceneGraphResponse::run_op`, as every op's entry does, and `dock.rs` answers
with `AppState::start_op`. Its hover text says what it does and then
what the model holds now (`state::edits::colour_model_state`):

> Reset the colour model to the identity model, as one version: every image
> not calibrated and every camera without a vignetting curve and with the
> identity response. Reads no files. Runs on a worker thread; Undo (Ctrl+Z)
> puts the colour model back. 17 of 17
> images are calibrated; the last joint calibration's held-out leftover is
> R 0.089, G 0.078, B 0.116 stops; cameras with a calibrated response: 0 of
> 1.

The last sentence reads `1 of 17 images is calibrated; …` for one image,
ends `cameras with a calibrated response: 1 of 2.` with the count of the
cameras whose response is calibrated of the reconstruction's cameras, and
reads *"No image is calibrated."* for a model whose only fitted part is a
curve, or *"No image is calibrated; cameras with a calibrated response: 1
of 1."* where some camera's response is calibrated. It is greyed, with the
reason as hover text, by `op_refusal`
([`run_op.rs`](../../../crates/sfm-explorer/src/state/edits/run_op.rs)),
which the menu entry, the wire's tool and the start itself all ask:

1. an operation is already running on the node (the busy sentence);
2. a camera model proposal is open on the node (*"Apply or cancel the camera
   model proposal first."*);
3. the node holds the identity model, which leaves nothing to drop, as the op's
   own check finds:
   *"‹label› holds the identity colour model: no image is calibrated and no
   camera has a vignetting curve or a response."*

So the entry is live exactly when there is a model to drop, and its hover text
then says what that model holds, and greyed it says that there is none: the
entry is where a person reads the state of the model, as `Drop Patch
Surfaces` says whether a node holds patch surfaces.

Over MCP the same action is `drop_colour_model`, which defers to the worker
and comes back with the version.

---

## Mechanism

The edit is the op `drop_colour_model` of `sfmtool-ops`
([`colour_model.rs`](../../../crates/sfmtool-ops/src/colour_model.rs),
[../../ops.md](../../ops.md#the-ops)), which has no settings. The viewer runs it
through `AppState::start_op` as the background task `Drop colour model`
(cancellable, `Kind::Edit`, slow queue, locking its node). On the worker the op
reads the cancel flag, folds the overlay in where it is not empty, in a
`materialise` phase, reads the flag again and calls
`SfmrReconstruction::drop_colour_model`, which returns the value with the
identity model and a `DroppedColourModel`: how many images the model held as
calibrated, how many cameras had a curve and how many had a calibrated
response. The drop is one copy of the value with no poll inside it, so the
flag is not read during it. It runs on a worker as the patch surface
pair does, since the copy is of every column of the value.

The op's output is always the next version, whose map is the fold's, since no
point moves, and its values are the counts, with those of the images and cameras.

---

## The version

| | Drop Colour Model |
|---|---|
| Version label | `Dropped the colour model of seoul_bull` |
| Entry | `Dropped the colour model of seoul_bull: 17 of 17 images were calibrated, 1 of 1 camera had a vignetting curve and 0 had a calibrated response`, then the serials |

The entry's counts are the `DroppedColourModel`'s, over the reconstruction's
images and cameras, and read correctly for one and for many (`1 of 17 images
was calibrated`, `0 of 2 cameras had a vignetting curve and 1 had a
calibrated response`), in the words `sfm xform --drop-colour-model` prints.
**Undo** (Ctrl+Z) steps back to the version before, whose colour model is the
one dropped, bit for bit; Redo steps forward again. A refusal pushes no version and writes one
failed entry beginning `Drop colour model of seoul_bull refused:`.

---

## Testing

In
[`colour_model/tests.rs`](../../../crates/sfm-explorer/src/state/edits/colour_model/tests.rs),
beside the calibrations' tests ([calibrate-colour-model.md](calibrate-colour-model.md)
§ "Testing"), but for the words, which are in
[`sfmtool-ops/tests/run_contract.rs`](../../../crates/sfmtool-ops/tests/run_contract.rs):

- **The drop** of a calibrated demo scene pushes one version labelled
  `Dropped the colour model of demo`, whose entry counts the five calibrated
  images, and holds the identity model; undo gives back the calibrated model
  bit for bit.
- **The refusal** on the identity model is the greyed entry's sentence, logged
  as a failure with no version pushed.
- **The words** for one and for many, and the hover text's state for one
  image, for many and for none, with and without a calibrated response.
- **The Scene tree entry** is live on a calibrated model and dead on the
  identity model, and its hover text carries the model's state
  ([`scene_graph/tests.rs`](../../../crates/sfm-explorer/src/scene_graph/tests.rs)).
- **The operation is cancellable**, held to the claim by the test that cancels
  every operation declaring so
  ([`background/tests.rs`](../../../crates/sfm-explorer/src/background/tests.rs)).
- **The wire**: `drop_colour_model` defers and comes back with the version, and
  is refused at once on the identity model
  ([`mcp/tests/edit.rs`](../../../crates/sfm-explorer/src/mcp/tests/edit.rs)).

---

## Non-goals

- **Dropping part of the model**, such as one camera's curve or one image's
  record. The drop is of the whole model; a joint calibration replaces it, and
  a record of an image added since is left not calibrated by the operation that
  adds it.
