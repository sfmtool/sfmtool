# The Colour Model Panel, and the Colour Model in Track View

**Status:** Draft. Nothing here is built. The colour model, its calibration
and its storage are, and so is Track View's *Colour Correction* box.

Amends:
[gui/edits/calibrate-colour-model.md](../gui/edits/calibrate-colour-model.md),
whose § "Non-goals" says the viewer has no panel of the model's figures and
links this draft. If built, it also changes
[gui/scene-graph.md](../gui/scene-graph.md),
[gui/panel-layout.md](../gui/panel-layout.md),
[gui/track-view.md](../gui/track-view.md),
[gui/track-table.md](../gui/track-table.md),
[gui/interaction-rules.md](../gui/interaction-rules.md),
[gui/cross-panel-hover.md](../gui/cross-panel-hover.md),
[gui/background-tasks.md](../gui/background-tasks.md),
[gui/mcp-server.md](../gui/mcp-server.md) and
[core/analysis/track-table.md](../core/analysis/track-table.md).

## Purpose

A reconstruction's colour model says how much brighter each photograph is than
the others and in which channels, how each camera darkens toward its corners
and stores its highlights, and how the brightness of each point's patch changes
with the direction it is seen from
([core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)).
SfM Explorer shows part of this as text: the Action Log row of *Calibrate
Colour Model*, and *Drop Colour Model*'s hover text. A person cannot see which
images are far from the rest, what a camera's curves look like, which points
carry a large view-direction term, or how one view of a point compares with
what the model predicts for it.

This draft proposes a panel with the model's numbers as tables, plots and
histograms, and three additions to Track View for the point it shows.

## What is stored and what has to be computed

| Shown | Source |
|---|---|
| Per image: exposure offset, three channel offsets, calibrated or not | Stored: `ColourModel::images` |
| Per image: a standard error of the exposure offset, and one that holds for each of the three channel offsets | Stored: `StoredColourModel::image_record_standard_errors` |
| Per camera: a vignetting curve per channel and its covered radius; one response curve, common to the channels, and its covered level | Stored: `ColourModel::vignetting`, `ColourModel::response` |
| Per camera: whether each curve is kept | The response has a stored status. The vignetting has none; it is not kept where `CameraVignetting::is_zero` |
| Per camera: *why* a curve is not kept, and the curves' standard errors | Not stored. They are in the calibration's report, `ColourCalibration`, from which the Action Log row is written |
| Per point: the view-direction term, three coefficients, and whether the point has one | Stored: `PointSet::view_direction_terms` |
| For the reconstruction: the held-out leftover and view spread, the figures the terms were fitted under, each image's connected set | Stored: the calibration record |
| Per view of a point: the residual | Neither stored nor reported by any function. It needs the photographs (§ "The residual") |

Everything but the residual is read from the version at the cursor without
opening a file.

## The panel: Colour Model

This draft proposes a panel titled **Colour Model**, `Tab::ColourModel`, wire
name `colour_model`. It takes the name of what it shows, as *Camera Intrinsics*
does, because the two panels named *View* each show one focused item, a track
or a measurement, and this one shows a part of the whole reconstruction.

**It follows the selected reconstruction**, as Track Table does. Its home is
the group of Track View, Measurement View and Camera Intrinsics, behind them,
with their home edge and share
([panel-layout.md](../gui/panel-layout.md#home-positions)). It is the twelfth
entry of the Panels menu and of `Tab::ALL`. A layout file saved before it
exists loads with it closed.

**The Scene tree has one row for it**, `Colour Model`, directly under the
Camera Intrinsics group, with no eye since it draws nothing in the 3D view:

```
▾ 👁 S 🖱 ▪ kerry_park                      380 pts · 48 imgs · 2 cams
  ▾   Camera Intrinsics (2)
      Colour Model  48 of 48 images · leftover 0.21 stops
  ▸ 👁 Camera Images (48)
```

The leftover is the largest of the three channels' held-out leftovers. The row
is always there, since every reconstruction holds a colour model. With the
identity model it reads `Colour Model  not calibrated`, in the weak text
colour. It is a row and not a group: its images are the Camera Images rows and
its cameras the Camera Intrinsics rows already.

- **Click** selects the reconstruction, which the panel follows. It does not
  raise the panel, by G1 of the
  [interaction rules](../gui/interaction-rules.md#the-rules).
- **Double-click** also raises the panel through `show_panel_beside`. G2 has
  no row for a target of this kind, so its table gains one: *a part of the
  reconstruction that one panel shows: raise that panel*.
- **Right-click** offers *Calibrate Colour Model*, *Calibrate Images Not
  Calibrated* and *Drop Colour Model*, the entries of the reconstruction row's
  menu, laid out by the same code (G8).

**Layout.** A header line, then the sections *Images*, *Cameras*, *Points* and
*Residuals* in one scrolling column, each of which can be collapsed (the
numbers here and below are illustrations):

```
kerry_park · 48 of 48 images calibrated
held-out leftover  R 0.183  G 0.183  B 0.210 stops
▾ Images      [histogram: exposure]  [histogram: R] [G] [B]
              table, one row per image
▾ Cameras     #0  [vignetting plot] [response plot]
              #1  …
▾ Points      316 with a view-direction term · 64 without
              [histogram: term size]                   [List in Track Table]
▾ Residuals   [Compute Residuals]
```

**With the identity model** the panel shows the header `No image is
calibrated.` and a line naming *Calibrate Colour Model*, and no section. An
image added after a calibration is a row of the Images table that reads `not
calibrated`, and the header counts it.

**Histograms** are those of the Camera Intrinsics panel
([camera-intrinsics.md](../gui/camera-intrinsics.md#2-parameters)): the bin
rule there (about `√n` bins, 2 to 20, their width a round step), the mean as a
solid line with dashed lines two standard deviations either side, a tooltip per
bin, and a click that selects one member of the bin and, clicked again, the
next. Their code,
[histogram.rs](../../crates/sfm-explorer/src/intrinsics_detail/histogram.rs),
moves to where both panels can call it. It outlines the bin that holds the
selected item. Two things are added: the bin that holds the hovered item is
marked too, and a population over 400 values, for which the bin count is at its
limit, is binned over its 1st to 99th percentile, with the values past each end
counted in an end bin labelled as such.

## Images

One row per image, sorted by a click on a heading as Track View's and Track
Table's rows are (`crate::table_sort`):

| Column | Content |
|---|---|
| Img, Name | as in Track View |
| Exposure | `Δt` and its standard error, `+0.42 ± 0.01`, in stops |
| R, G, B | the three channel offsets in stops, which sum to zero |
| ± | the one standard error that holds for each channel offset |
| Set | the image's connected set; shown only where there is more than one |

Exposure sorts by distance from the mean first, so the images farthest from
the rest come first. An image that is not calibrated reads `not calibrated` in
place of its numbers and is in no histogram. A standard error that is not known
(`NaN`) reads `-`.

There are four histograms: the exposure offsets, and the offsets of each
channel. **The exposure of one connected set relative to another is unknown**,
so where there is more than one set a chooser says which one the histograms
show, starting with the largest.

- **Click** a row or a bin: G1 for an image, through the `AppState::click_*`
  method for images, so the Image Browser, the 3D view, Image Detail and Track
  View follow.
- **Double-click** a row: G2, camera view through the image. **Right-click**:
  the image menu (`image_menu::show`).
- **Hover** a row or a bin: sets `hovered_image` and clears `hovered_point`
  through `AppState::own_hover`. The row of an image selected or hovered
  elsewhere is drawn so here, and a selection made elsewhere scrolls to its row.

## Cameras

One block per camera, drawn with the painter code of the projection plot
([plot.rs](../../crates/sfm-explorer/src/intrinsics_detail/plot.rs)). A click
on a block's title selects the camera.

- **Vignetting.** x is the normalised radius, 0 at the image centre and 1 at a
  corner; y is `log2 v` in stops, one line per channel, labelled `R`, `G` and
  `B` at its end so that colour is not the only thing that tells them apart. A
  vertical line marks the covered radius. Past it the lines are dotted: the
  model holds them level there, since almost no observation reaches that far.
- **Response.** x is the pixel's brightest stored value, 0 to 255; y is
  `log2 w` in stops. There is one line, since the response is the same for the
  three channels. Vertical lines mark stored value 128, where the curve starts,
  and the covered level, past which the line is dotted.
- **Kept or not.** The plot's title says `Vignetting: kept, to radius 0.73`,
  `Vignetting: not kept`, `Response: calibrated, to stored level 236` or
  `Response: not calibrated`. A curve that is not kept is drawn as its zero
  line. The panel does not say why it was not kept, or give the curve's error,
  since the file holds neither ([open question 4](#open-questions)).

## Points

A term is three coefficients `b = (b_u, b_v, b_n)`, in stops, along the unit
vectors of the patch's `u` and `v` and along its outward normal. The patch is
`b · d` stops brighter from the unit direction `d` than the light the term
leaves
([formats/sfmr-file-format.md](../formats/sfmr-file-format.md#the-view-direction-term)).
The coefficients are first-order spherical-harmonic coefficients up to a
constant factor; the interface says *view-direction term*, the
[glossary](../GLOSSARY.md)'s word.

**The size of a term** is the length of that vector,

```
size = √(b_u² + b_v² + b_n²)      stops
```

It is the largest value `b · d` takes over all directions, and it does not
depend on which way the patch's `u` axis points. Two directions differ by at
most twice the size.

Beside it the panel uses the term's **range over the views**, the largest less
the smallest `b · d_j` over the directions `d_j` of the point's calibrated
views. A term can be large along a direction no photograph was taken from, and
the range says how much of it the photographs show.

The section has the count of points with a term and without, the count that
have none because fewer than the stored `min_views` of their views are of
calibrated images, and the histogram of the sizes. A note under it says that a
point with few views has a small term partly because the fit draws its
coefficients toward zero.

- **Click** a bin selects one of its points through `AppState::click_point`,
  and further clicks step through the bin in order of size.
- **List in Track Table**, a control (G10), sets the Track Table's query to
  the bin last clicked, or to all points with a term, sorted by size, and
  raises that panel through `show_panel_beside`. The table is where many points
  are listed, dimmed in the 3D view and selected, so this section has no list.
- **Hover** a bin sets `hovered_point` to the point a click would select.

## The residual

**One definition is used everywhere: the panel, Track View, the Track Table
and the wire.** For one point, over its views `j` in calibrated images, and per
channel `c`:

```
x_jc = median over texels t of  log2( L_jc(t) / M_c(t) )
s_c  = median over views j of   ( x_jc − b · d_j )
r_jc = x_jc − b · d_j − s_c                               stops
```

`L_jc(t)` is the view's light at texel `t` in the common colour space, read at
the stored keypoint. `M_c(t)` is the median of that light over all the point's
views that read the texel, view `j` among them. The texels are those at least
two views read, with no clipped pixel under them. `b` is the point's stored
term, and zero where it has none. `s_c` is the point's level, which the file
does not store and which has to be read from its views.

So `r_jc` is what the view shows less what the stored model predicts for it, in
stops, positive where the view is brighter. The model is the one fitted on all
the views. The residual is split as the calibration's leftover is:

- **level**: the mean of `r_jc` over the three channels;
- **chroma**: what is left of each channel, `r_jc − level`, given as one number
  by its root mean square over the channels.

A view has no residual where its image is not calibrated, where its point has
no patch frame or fewer than two calibrated views, or where it reads no texel.
A point at infinity has no term but has residuals.

**The stated uncertainty** beside a residual is the size expected of it:

```
level   √( η² + σ_t² + k s²/n )
chroma  √( κ_x² + σ_x² )
```

`σ_t` and `σ_x` are the standard errors of the image's record, `k s²/n` is the
noise of the reading over its `n` texels, whose values have the spread `s`. `η`
and `k` are stored in the calibration record's `view_direction_term`
([clear-inconsistent-colour.md § The view-direction
term](../core/reconstruction/clear-inconsistent-colour.md#the-view-direction-term)),
and `κ_x` is computed from the record's chromatic view spread and record
variance ratio ([§ The
statistic](../core/reconstruction/clear-inconsistent-colour.md#the-statistic)).
For a point with no term, `η₀` stands in place of `η`. Where the record holds
no `view_direction_term`, its common view spread stands in place of the first
and third terms. `η` was read from a view's light summed over the channels,
which for a coloured patch is not exactly the mean of three channels' readings,
so the level's uncertainty is approximate.

These figures are read from views the fit did not see, and the residual is of a
view the fit did see. A view pulls the level and the term of its own point
toward itself, so **at a point of few views a residual is smaller than the same
error would give at a point of many**. The interface shows the number of views
beside a residual for this reason, and its hover text says it.

**What computes it.** No function gives this number. The colour test of
[clearing inconsistent
colour](../core/reconstruction/clear-inconsistent-colour.md#the-statistic)
compares each view with the point's *other* views, texel by texel, through a
term solved again without the view, and reports flagged texels rather than
stops. Its statistic is another quantity, so it is not reused here. Its crop of
a view in the common colour space and its reading of a view's gain against its
point's median (`read_light_gains` in
[tile_gain.rs](../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/tile_gain.rs))
are what `x_jc` needs, per channel. This draft proposes one core function
beside them, public, taking the reconstruction, its photographs, the points
wanted and a `&Progress`, and giving a residual and its uncertainty per
observation. Its binding returns the same arrays to Python.

**When it runs.**

- **For the point in Track View**, as part of the live evaluation, which has
  the photographs of the track's views decoded.
- **For the whole reconstruction**, when asked by the *Compute Residuals*
  button. It reads every photograph the points observe and renders each
  observation once, so it is an operation, `Compute colour residuals`,
  cancellable, in the slow queue. It pushes no version and locks no node. The
  answer is kept in a cache keyed by `(ReconId, document_serial)`, as the track
  table's is, and is not written to the file. After an edit the section says
  `Computed for v4; the reconstruction is at v5` with the button beside it, and
  an undo to `v4` shows the answer again.

**The section** then shows two histograms over every view, of the level and of
the chroma, and under each a row of ticks at the values of the selected point's
views. A click on a bin selects the point and the image of one of its views, so
Track View shows the row, and steps through the bin by value. G1's table of
what a Ctrl-click clears has no row for a view of a point, so it gains one: the
point, and the image stays. A hover over a bin sets `hovered_point`. A tick is
the selected point's view in one image: it hovers and selects that image.

## Track View

**The residual column.** A column *Colour* follows *Self-similarity*, at the
track stage:

```
+0.12 ± 0.07 level
 0.03 ± 0.05 chroma
```

It sorts by the level residual's magnitude over its uncertainty, largest first.
No bar judges it and it changes no verdict. It reads `-` for a view with no
residual, and its hover says which reason holds, the values per channel and the
number of views. For a track being edited, the level and the medians are taken
over its `in` rows at their keypoints as they stand, and an `out` row is
compared with those.

**Tiles through the model.** The *Colour Correction* box already switches the
tiles between the photographs' colours and the reference photograph's colours
through the model
([track-view.md](../gui/track-view.md#colour-correction)). It does not apply the
view-direction term. This draft proposes a second box beside it, *View
Direction*, live while the first is ticked and the point has a term, that also
multiplies each tile's light by `2^(b · (d_ref − d_j))`, which brings it to the
brightness the term predicts from the reference's direction. Where the model is
right for the point, every tile then matches the track's patch. Like *Colour
Correction*, it changes what is drawn and nothing else.

**The picture of the term.** Under the header, above the toolbar, a line `View
direction: 0.41 stops, 0.28 over the views` opens a picture 160 points square,
with its scale beside it. The line is closed when the viewer starts, and its
state is kept for the session. The picture is a disc: the hemisphere of
directions in front of the patch, seen along its normal.

- **Position.** The centre is the patch's normal. The distance from the centre
  is the viewing angle, with rings at 30° and 60° and the rim at 90°. `+u`
  points right and `+v` up, as in the track's patch picture and its tiles, so a
  photograph taken from the right of the patch is marked on the right.
- **Shade.** The colour at a direction `d` is `b · d` less its mean over the
  point's calibrated views, in stops: the predicted change from what the views
  show on average. It is on a diverging ramp whose ends are equal and opposite,
  with the scale printed. Outside the convex hull of the marks the shade is
  drawn at reduced strength, since the model says nothing of directions the
  point was not photographed from.
- **Marks.** One per view at its direction `d_j`, filled in the same ramp by
  what the view shows, `b · d_j` plus its level residual, less the same mean.
  A mark the colour of the disc around it agrees with the prediction; one that
  stands out does not; and a view far from all the others is seen to be. A view
  of an image that is not calibrated is an empty circle, and a view from behind
  the patch is a triangle on the rim.
- **Hover and click.** A mark stands for its view's row. Hovering it sets
  `hovered_image`, highlights the row and shows the image's name, the viewing
  angle, the prediction and the residual. Hovering a row, or the image in
  another panel, highlights the mark. A click does what a click on the row
  does (G8), and in Edited mode the modifier clicks follow G12.
- **A point with no term** has the line `View direction: no term`, followed by
  the reason where the stored data give it: fewer views than the calibration
  asks for, a point at infinity, no patch normal, or no calibrated image. The
  picture still opens, with the marks on a disc of no shade. It is absent for a
  point at infinity or with no patch frame, and at the cluster stage.
- **While editing**, the term is the one a commit would write: the stored
  coefficients carried into the patch frame as it stands, by
  `carry_view_direction_term`, and no term after a change that drops it.

## Track Table

Three columns, hidden until chosen in the *Columns* menu:

| Heading | Column | Kind |
|---|---|---|
| Dir. term (stops) | `view_direction_term_size_stops` | stored: read straight off the coefficients |
| Dir. range (stops) | `view_direction_term_range_stops` | computed, from the coefficients and the cameras' positions |
| Max. colour res. (stops) | `max_colour_residual_level_stops` | the largest magnitude of the level residual over the point's views |

A point with no term has no value in the first two, rather than 0, which is a
term fitted at zero. All three sort largest first.

The third differs from every column there is: `TrackTable::compute` takes the
reconstruction alone, and this column needs the photographs. It is read from
the residual cache. Until residuals are computed for the version, its cells
read `…` and the line under the header says that *Compute Residuals* in the
Colour Model panel fills it. Ticking the column does not read every photograph.

## MCP

Under the conventions of [mcp-server.md](../gui/mcp-server.md), with
`camera_image` and `camera_intrinsics` as its words for the two things:

| Tool | Proposed |
|---|---|
| `get_scene` | `colour_model` gains `points_with_view_direction_term` |
| `get_colour_model` (new, read) | The header's figures, the figures of the terms, per `camera_intrinsics_index` its coefficients, covered radius and level and whether each curve is kept, and each histogram's `edges` and `counts` as the panel bins them |
| `get_colour_records` (new, read) | Every camera image's offsets, standard errors, `calibrated` and connected set, paged as `list_camera_images` is |
| `get_point` | `view_direction_term`: `null`, or its `coefficients_stops`, `size_stops` and `range_stops` |
| `get_bench_track` | Per observation, `colour_residual`: `null`, or `level_stops`, `chroma_stops`, their uncertainties and `stops_rgb` |
| `get_colour_residuals` (new, read) | The residuals of a page of observations with the two histograms. It starts the operation where the cache has no answer for the version, and waits, as `find_points` does |
| `find_points` | The three columns. A query that names the residual column while the cache has none is refused with a sentence naming `get_colour_residuals` |

`show_panel`, `hide_panel`, `screenshot` and `get_window_layout` take the panel
name `colour_model`. Each bin, mark and box is a named widget, so `get_widgets`
lists it and `click` presses it. The two Track View settings are read and set
that way, as *Colour Correction* is.

## Open questions

1. **One panel with sections, or a panel each for images, cameras and
   points?** *Recommended: one panel.* The sections are read together, and the
   right-hand group has three tabs already.
2. **Are the residuals computed on demand, or by Calibrate Colour Model and
   stored?** *Recommended: on demand.* A stored value would be out of date
   after an edit of a keypoint, an observation or a normal, would change the
   file format, and would be one more thing for every edit to carry.
3. **What is the size of a term: the length of the coefficients, or the range
   over the point's views?** *Recommended: the length for the histogram, with
   the range beside it as a column.* The length needs only stored values. If
   most large terms turn out to lie along directions with no view, the range
   should take its place.
4. **Should the file store why a camera's curve was not kept, and the curves'
   standard errors?** *Recommended: not for this panel.* The Action Log row of
   the calibration gives the reasons. If a person needs them on a file opened
   later, it is a change to the format, to be decided there.
5. **How are large populations binned?** *Recommended: the existing bin rule
   over the 1st to 99th percentile, with counted end bins.* The alternative is
   the full range, where one far value puts nearly every point in one bin.
6. **Does the picture of the term belong in Track View or in the Colour Model
   panel?** *Recommended: Track View.* It is about one point, its marks are
   that panel's rows, and hovering between the two is the use of it.
7. **What does the shade's zero stand for: the mean over the views, or the
   reference view?** *Recommended: the mean.* It exists for every point with
   views. The reference would match the *View Direction* box, which is read
   against the reference's patch.
8. **Should a double-click on the Scene tree's row raise the panel?**
   *Recommended: yes,* with the new row in G2's table. The alternative is a
   row with no double-click, and the Panels menu to raise it.

## Build order

Each step is a pull request that is useful without the ones after it.

1. The panel, the Scene tree's row and the Images section, with the histogram
   code moved where both panels call it; `get_colour_model` and
   `get_colour_records`.
2. The Cameras section.
3. The term's size and range as Track Table columns and in `get_point`, and the
   Points section.
4. The picture of the term in Track View, its marks filled in one plain colour,
   and the *View Direction* box.
5. The core residual function and its binding, the *Colour* column in Track
   View, and the marks filled by what each view shows.
6. The operation over the whole reconstruction, its cache, the Residuals
   section, the residual's Track Table column and `get_colour_residuals`.
