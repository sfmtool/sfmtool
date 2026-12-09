# Fill surface gaps: the command and the viewer edit

**Status:** Draft. Amends
[core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md), which
specifies the core operation `bench::fill_surface_gaps` and its Python
binding, both built. This draft proposes the two callers that are not built:
an `sfm xform` option and an SfM Explorer edit with its MCP tool. Decided:
both call the one core function and add no rule of their own, and a fill-in
stays an ordinary point with no mark in the file. Not decided: the names, the
review list's shape, and how a caller states the keypoint noise.

## Why two callers

The operation is used in two ways
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md)): to
make a sparse set of patches denser, which a pipeline does without anyone
watching, and to check a reconstruction by looking at the fill-ins that
disagree with a neighbour, which a person does in the viewer. The command
serves the first and the edit the second.

## `sfm xform --fill-surface-gaps`

A transform of `sfm xform`, beside `--refine-normals`
([cli/reconstruction/xform/refine-normals-command.md](../cli/reconstruction/xform/refine-normals-command.md)):

```bash
sfm xform in.sfmr out.sfmr --to-patch-surfaces --refine-normals --fill-surface-gaps
sfm xform in.sfmr out.sfmr --fill-surface-gaps keypoint_sigma_px=0.05
```

- It reads the workspace's source images, as `--refine-normals` does, and
  needs an `embedded_patches` reconstruction that holds patch surfaces. One
  that holds none is refused with the sentence that names
  `--to-patch-surfaces` and `--refine-normals`.
- Its argument takes `name=value` settings of `FillSurfaceGapsOptions`, as
  `--refine-normals method=NAME` takes its one. At least `keypoint_sigma_px`
  is offered, since it is the setting a capture's own measurement replaces.
- It prints the run's stages with a count of sites that climbs, and then one
  summary: the sites, the refusals by reason, the fill-ins written and the
  drops by reason, and how many fill-ins agree with both neighbours.
- A transform class in `src/sfmtool/xform/` calls the binding and holds no
  rule of its own. Its spec is a new file under
  `specs/cli/reconstruction/xform/`.

Open:

- Whether the summary's agreement line is enough for a pipeline, or the
  report is also written as JSON beside the output for a later step to read.
- Whether the command repeats the run until a run adds no point (a second
  run can fill gaps between the first run's fill-ins), or runs once and
  leaves repeating to the caller.

## SfM Explorer: *Fill Surface Gaps*

An entry on a reconstruction row's context menu, beside *Refine All Normals*
([gui/edits/refine-all-normals.md](../gui/edits/refine-all-normals.md)) and
*Refit All Points*, and built as they are: a background task that runs the
core function on the version at the cursor, with the Background Tasks
panel's progress and cancel, and one new version when it ends, so one Undo
removes every fill-in of the run.

- **The review list.** The run's report stays with the version it made: a
  panel, or a mode of the Track Table
  ([gui/track-table.md](../gui/track-table.md)), lists the fill-ins with
  their two neighbours and their agreement with each, sorted by
  `FillIn::worst_abs_z`, worst first. A click on a row selects the fill-in's
  point (G1) and a double-click shows it in Track View (G2), by the
  interaction rules ([gui/interaction-rules.md](../gui/interaction-rules.md)).
  The dropped sites are listed too, with their reasons.
- **Rejecting a fill-in** is deleting its point, the edit the viewer already
  has; the list offers it for the selected rows.
- **The keypoint noise** is a setting of the edit, with the core default.
- **The MCP tool** `fill_surface_gaps` starts the same edit and returns the
  report: the counts, and per fill-in its point, neighbours and agreement.
  It behaves as `refine_all_normals` does
  ([gui/mcp-server.md](../gui/mcp-server.md)): it runs on a worker thread,
  writes its row in the Action Log, and is refused while another operation
  runs on the node.

Open:

- Where the report lives once the session ends. A fill-in carries no mark in
  the file, so a reopened file cannot say which of its points a run added.
  A saved session recording
  ([session-recording.md](session-recording.md)) would hold the edit and its
  parameters; whether the report should be written beside the `.sfmr` file
  is not decided.
- Whether the list is a panel of its own or a filter of the Track Table.
- Whether the edit offers to run on the selected points' neighbourhood only,
  which the core function does not yet take: it would need an option naming
  the points whose pairs are examined.

## What the core function may need for these

- **A list of points to examine.** Both callers can run the whole
  reconstruction. A viewer edit limited to a selection would need
  `FillSurfaceGapsOptions` to take the points whose pairs are candidates, as
  `RefineNormalsOptions::point_indexes` does.
- **The keypoint noise from the capture.** The core spec's § "The keypoint
  noise" says why the value is stated and not read from the reconstruction.
  If a rule is found that a solve's pose error does not inflate, it becomes
  a core function both callers use to fill the option.
