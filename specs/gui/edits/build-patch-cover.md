# Build Patch Cover

An action on a reconstruction's row in the Scene tree that replaces its points
with a **patch cover**: a few patches, each as large as the photographs agree on
one surface, that together cover what they can of the photographs. Thousands of
small patches describe one surface many times over, and the cover shows the shape
of the scene with few. The cameras and the images stay as they are. It runs on a
worker thread, can be cancelled, and installs the cover as the node's next
**version**, whose undo brings the points back.

Related specs:
[../../core/bench/patch-cover.md](../../core/bench/patch-cover.md) (the operation
underneath: where patches start, how one grows, which are kept and the settings),
[../../ops.md](../../ops.md) (the op, and how the viewer and the wire run any op),
[prune-covered-observations.md](prune-covered-observations.md) (the entry above
it), [../scene-graph.md](../scene-graph.md) (the menu),
[../mcp-server.md](../mcp-server.md) § "`build_patch_cover`" (the wire).

## Invocation

Right-click a reconstruction's row in the Scene tree and choose `Build Patch
Cover...` (G3 of [../interaction-rules.md](../interaction-rules.md) opens the menu;
the entry is a control, G10), directly under `Prune Covered Observations...` and
above `Add Images...`. It acts on the node the menu was opened on, not on the
selection, and opens the dialog every op has
([../property-sheet.md](../property-sheet.md#the-dialog-of-an-op)), whose `Run`
starts the run. The dialog's rows are the nine settings, in core's order:

| Row | Setting | Default |
|---|---|---|
| Min texel width | `min_texel_px` | 1.5 px |
| Max measuring views | `max_measuring_views` | 12 |
| Min ZNCC | `min_zncc` | 0.6 |
| Min kept share | `min_kept_share` | 0.39 |
| Min observations | `min_observations` | 3 |
| Min new share | `min_new_share` | 0.3 |
| Recentre | `recentre` | on |
| Stop share | `stop_share` | 0.005 |
| Stop starts | `stop_starts` | 40 |

The entry is greyed, with the reason as hover text, by
`state::edits::op_refusal`, which the dialog, the wire's tool and the start of the
run also ask. After a running operation and an open camera model proposal, the
reasons are those of core's `build_patch_cover_preconditions`:

1. the observations are `.sift` feature indexes (a `sift_files` reconstruction),
   with or without patch frames: *"A patch cover needs an embedded_patches
   reconstruction; this one's observations are .sift features, so convert it to
   embedded patches first."*;
2. the points carry no patch frame: *"The points carry no patch frame, so there is
   no patch to start a cover from."* A file of embedded patches always has them, so
   this is the answer for a value in memory alone;
3. no image carries a pose.

Nothing is converted without being asked for.

## The version

The operation is the op `BuildPatchCover`
([`build_patch_cover.rs`](../../../crates/sfmtool-ops/src/build_patch_cover.rs)),
which `AppState::start_op` runs as the background task `Build patch cover`. It
decodes the photographs that some live point observes, merges the pending point
edits, and calls core's `build_patch_cover` on that. The bar splits 1 : 9 between
the decode and the rest. A photograph that cannot be read fails the run, and a
cancelled run or a failed one pushes no version.

| | A run that keeps a patch | A run that keeps none |
|---|---|---|
| Points | the cover's patches | the input's, pending edits merged |
| Version label | `Built a patch cover of seoul_bull` | the whole sentence |
| Sentence | the patches, the share of the photographs they cover, the points they replace | that no patch was kept, and that the points stay |

Both sentences then say from how many starts, how those ended, how many points no
patch starts from and why, and whether the run stopped with starts left. A run that
keeps no patch gives no empty reconstruction: on a node with no pending edits its
version shares the reconstruction of the one before it.

```text
Built a patch cover of seoul_bull: 62 patches cover 22.4% of the photographs, in the
place of 623 points, from 287 starts (62 kept, 38 covered already, 110 with no surface
measured, 52 with too little of the patch kept, 7 with too few observations, 18 with too
little newly covered), stopped because the last starts added little (v0 → v1)
```

**No point of the input is a point of the cover.** The run's map leads every point
of the input nowhere, and every patch back to none, so what the viewer holds by
point ends at the version's edge in both directions:

- **The selection** is cleared when the version lands, and a selection on a patch
  by the undo. It does not come back with the undo or the redo, as for a point that
  an edit deletes.
- **A bench track** stays on the bench with all it holds. The point it came from
  does not resolve at the cover's version, where a commit of the track writes a new
  point, and resolves again once the run is undone.
- **A point id** names a point of the version it was read at
  ([../document-model.md](../document-model.md)), and resolves to none across the
  run.

**Undo** gives the version before the run, its points at the indexes they had, and
Redo the cover.

## Testing

The core function's tests are
[../../core/bench/patch-cover.md](../../core/bench/patch-cover.md) § "Testing", and
the op's are [../../ops.md](../../ops.md) § "Testing". The viewer's run over the scene
of the op's tests, a textured plane seen by eight pinholes with three patches on it:

- [`run_op/tests/build_patch_cover.rs`](../../../crates/sfm-explorer/src/state/edits/run_op/tests/build_patch_cover.rs):
  the version of a run, its label and values, the selection and a bench track's
  point there, after the undo and after the redo; and a run that keeps no
  patch, which leaves the reconstruction and the selection, with a deletion pending
  too.
- [`op_settings_prompt/tests/build_patch_cover.rs`](../../../crates/sfm-explorer/src/op_settings_prompt/tests/build_patch_cover.rs):
  the dialog's rows with their defaults, and `Run` at a setting made there.
- [`mcp/tests/build_patch_cover.rs`](../../../crates/sfm-explorer/src/mcp/tests/build_patch_cover.rs):
  what a call parses to and what it refuses, the reply of a run, the same values from
  `get_op_values`, the undo, and the refusal of a `sift_files` reconstruction.
- [`scene_graph/tests.rs`](../../../crates/sfm-explorer/src/scene_graph/tests.rs):
  where the entry is, the node it reports, and when it is greyed.
- [`background/tests.rs`](../../../crates/sfm-explorer/src/background/tests.rs)
  cancels the run with every other operation that says it can be cancelled.
