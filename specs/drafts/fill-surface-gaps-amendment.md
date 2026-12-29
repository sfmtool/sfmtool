# Fill surface gaps: a review list in the viewer

**Status:** Draft. Amends
[gui/edits/fill-surface-gaps.md](../gui/edits/fill-surface-gaps.md), SfM
Explorer's *Fill Surface Gaps* edit, and
[core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md), the
operation underneath. Built: the menu entry, the MCP tools
`fill_surface_gaps` and `get_fill_surface_gaps_report`, and the run's report
kept with the version it made for the session. This draft proposes what is
not built: a list of the fill-ins in the viewer, a control for the run's
settings, a place for the report after the session, and a run limited to some
points. Decided: the list's order, `FillIn::worst_abs_z` descending as
`FillSurfaceGapsReport::worst_first` gives it, and that a fill-in stays an ordinary
point with no mark in the file. Not decided: everything under "Open" below.

## What the viewer has, and what a review still costs

A person reviewing a run reads the three worst fill-ins off the Action Log's
entry and reaches each with Go to Point, or scrolls to the last rows of the
Track Table in point order
([gui/edits/fill-surface-gaps.md](../gui/edits/fill-surface-gaps.md)
§ "Reviewing what was added"). The whole list, with each fill-in's agreement,
is read only over MCP. So past the first three, a person without an agent has
the points and not their order: the Track Table has no column that says how a
fill-in agrees with its neighbours, and its rows do not say which points are
fill-ins.

## A review list

A list in the viewer of the fill-ins of the run behind the cursor
(`latest_run` in
[`mcp/fill_surface_gaps.rs`](../../crates/sfm-explorer/src/mcp/fill_surface_gaps.rs)),
in `worst_first`'s order, each row with
the fill-in's point, its two neighbours and its agreement with each (`z` and
`parallax_px`), read from the values the run's version already keeps.

- **Gestures** follow the interaction rules
  ([gui/interaction-rules.md](../gui/interaction-rules.md)): a click on a row
  selects the fill-in's point (G1) through `AppState::click_point`, a
  double-click puts its track on the bench and raises Track View beside the
  list (G2, G9), and a right-click opens the point's menu (G3). A neighbour
  shown in a row is a point too, and takes the same gestures.
- **Rejecting a fill-in** is deleting its point, the edit the viewer already
  has; the list offers it for the selected row, and the row leaves the list
  as it leaves `get_fill_surface_gaps_report`.
- **The dropped sites** are listed too, with their reasons, as
  `include_dropped` returns them. A dropped site has no point; its row can
  move the 3D view onto the site's centre (G4).
- **Out-of-date rows**: the list belongs to one version, and after an edit its
  indexes are followed to the cursor as the wire follows them, so no row
  names a point that is gone.

What it needs that does not exist: a place to draw it, and for the Track
Table form a column source that is not a `TrackTableColumn`, since the core
track table computes its columns from the reconstruction alone
([core/analysis/track-table.md](../core/analysis/track-table.md)) and the
agreement is in the session's report, not in the reconstruction.

## The settings

The menu entry runs at the core defaults, and only the wire states a setting.
A dialog in front of the run would state the
keypoint noise, `keypoint_sigma_px`, and perhaps the others. The one dialog that
serves every op ([ops.md](../ops.md#the-surfaces)) could be it, with the entry
renamed `Fill Surface Gaps...`.

## Open

- **Whether the list is a panel of its own or a mode of the Track Table**
  ([gui/track-table.md](../gui/track-table.md)). A mode gets the Crop and
  Patch pictures, the sort and the 3D filter for nothing, and needs the
  column source above; a panel is free of the table's one-row-per-point
  shape, which the dropped sites and the two neighbours do not fit.
- **Where the report lives once the session ends.** A fill-in carries no mark
  in the file, so a reopened file cannot say which of its points a run added.
  A saved session recording ([session-recording.md](session-recording.md))
  would hold the edit and its settings; whether the report should be written
  beside the `.sfmr` file, as `sfm xform --fill-surface-gaps report=PATH`
  writes it, is not decided.
- **Whether the report of a run that writes no fill-in should be read too.** The
  run makes a version and its values are kept with it, but
  `get_fill_surface_gaps_report` passes it over, so its dropped sites are read
  nowhere and its counts through `get_op_values`.
- **Which runs' reports are reachable.** The read returns the latest run
  behind the cursor. After two runs, the first run's fill-ins are listed only
  once the second is undone.
- **Whether the settings dialog is worth its cost**, and which settings it
  shows.
- **Whether the edit offers to run on the selected points' neighbourhood
  only**, which the core function does not take.

## What the core function may need for this

- **A list of points to examine.** The command and the edit both run the
  whole reconstruction. An edit limited to a selection would need
  `FillSurfaceGapsOptions` to take the points whose pairs are candidates, as
  `RefineNormalsOptions::point_indexes` does.
- **The keypoint noise from the capture.** The core spec's § "The keypoint
  noise" says why the value is stated and not read from the reconstruction.
  If a rule is found that a solve's pose error does not inflate, it becomes
  a core function the command and the edit use to fill the option.
