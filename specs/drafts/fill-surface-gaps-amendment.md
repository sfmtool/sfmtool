# Fill surface gaps: the viewer edit

**Status:** Draft. Amends
[core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md), which
specifies the core operation `bench::fill_surface_gaps` and its Python
binding, both built. Its first caller is built too, the `sfm xform` step
`--fill-surface-gaps`
([cli/reconstruction/xform/fill-surface-gaps-command.md](../cli/reconstruction/xform/fill-surface-gaps-command.md)).
This draft proposes the caller that is not built: an SfM Explorer edit with
its MCP tool. Decided: it calls the one core function and adds no rule of its
own, and a fill-in stays an ordinary point with no mark in the file. Not
decided: the names, the review list's shape, and how the edit states the
keypoint noise.

## Why a second caller

The operation is used in two ways
([core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md)): to
make a sparse set of patches denser, which a pipeline does without anyone
watching, and to check a reconstruction by looking at the fill-ins that
disagree with a neighbour, which a person does in the viewer. The command
serves the first and the edit the second. The command can write a run's
report as JSON for a review list made outside the viewer; the edit shows the
list beside the points it names.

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

## What the core function may need for this

- **A list of points to examine.** The command and the edit can both run the
  whole reconstruction. A viewer edit limited to a selection would need
  `FillSurfaceGapsOptions` to take the points whose pairs are candidates, as
  `RefineNormalsOptions::point_indexes` does.
- **The keypoint noise from the capture.** The core spec's § "The keypoint
  noise" says why the value is stated and not read from the reconstruction.
  If a rule is found that a solve's pose error does not inflate, it becomes
  a core function the command and the edit use to fill the option.
