# The Colour Model Panel's Residuals Section, and the Colour Model in Track View

**Status:** Draft. The panel, its Images, Cameras and Points sections, the Scene
tree's row, `get_colour_model` and `get_colour_records` are built and described
in [gui/colour-model-panel.md](../gui/colour-model-panel.md), and the size and
the range of a point's view-direction term, as two Track Table columns and in
`get_point`, in
[core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md#the-view-direction-terms)
and [gui/track-table.md](../gui/track-table.md), and the 3D view's *View
Direction* box in
[gui/patch-rendering.md](../gui/patch-rendering.md#view-direction). Nothing
proposed here is built. The colour model, its calibration and its storage are,
and so are the *Colour Correction* boxes of Track View and of the 3D view's HUD.

Amends: [gui/colour-model-panel.md](../gui/colour-model-panel.md), which says
the panel shows the images' records, the cameras' curves and the sizes of the
points' terms only and links this draft. If built, it also changes
[gui/track-view.md](../gui/track-view.md),
[gui/track-table.md](../gui/track-table.md),
[gui/interaction-rules.md](../gui/interaction-rules.md),
[gui/cross-panel-hover.md](../gui/cross-panel-hover.md),
[gui/background-tasks.md](../gui/background-tasks.md),
[gui/patch-rendering.md](../gui/patch-rendering.md),
[gui/mcp-server.md](../gui/mcp-server.md) and
[core/analysis/track-table.md](../core/analysis/track-table.md).

## Purpose

A reconstruction's colour model says how much brighter each photograph is than
the others and in which channels, how each camera darkens toward its corners
and stores its highlights, and how the brightness of each point's patch changes
with the direction it is seen from
([core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)).
SfM Explorer shows the images' and the cameras' parts of this in the Colour
Model panel, with a histogram of the sizes of the points' terms. A person cannot
see in which directions a point's term brightens it, or how one view of a point
compares with what the model predicts for it.

This draft proposes one more section for that panel and three additions to
Track View for the point it shows.

## What is stored and what has to be computed

| Shown | Source |
|---|---|
| Per point: the view-direction term, three coefficients, and whether the point has one | Stored: `PointSet::view_direction_terms` |
| For the reconstruction: the held-out leftover and view spread, the figures the terms were fitted under | Stored: the calibration record |
| Per view of a point: the residual | Neither stored nor reported by any function. It needs the photographs (§ "The residual") |

Everything but the residual is read from the version at the cursor without
opening a file.

## The panel's layout

Under the header and the *Images*, *Cameras* and *Points* sections, the panel
gains the section *Residuals*, in the one scrolling column, which can be
collapsed (the numbers here and below are illustrations):

```
kerry_park · 48 of 48 images calibrated
held-out leftover R 0.162, G 0.162, B 0.183 stops
▾ Images      (built)
▾ Cameras     (built)
▾ Points      (built)
▾ Residuals   [Compute Residuals]
```

With no image calibrated there is still no section. The histograms are those of
the Images section
([colour-model-panel.md](../gui/colour-model-panel.md#the-histograms)), with its
end bins for a population over 400 values.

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

## The 3D view

The HUD's *View Direction* box is built, and described in
[gui/patch-rendering.md § View Direction](../gui/patch-rendering.md#view-direction).
Two things about it are not.

**With the other proposal for these patches.**
[view-direction-term-stored.md § Part A](view-direction-term-stored.md#part-a-reading-the-stored-terms) proposes
that *Colour Correction* bring each patch to the mean direction of its views,
to make neighbouring patches match. That is a fixed direction and the box's is
the eye's. If that is built, a patch that *Colour Correction* has brought to `d̄`
takes `b · d̄` in place of `b · d_ref` in the box's gain, so that the term is
not counted twice.

### Linear light

The gain multiplies the sRGB-decoded texel, which differs from what the
patch's camera would have stored where that camera has a calibrated response
([patch-rendering.md § Linear light and stored levels](../gui/patch-rendering.md#linear-light-and-stored-levels)).

**Decided by the maintainer: this difference is accepted for now, and the
viewport moves to plain sRGB when the colour model has a solved transfer
function.** So the stored bitmap format does not change.

**Later, and not in this draft's build order.** Today's model has no full
transfer function for a camera: it takes the sRGB curve as exact at and below
level 128, and above it has one coefficient on `q²`, held past the covered
level. When the model solves for a camera's transfer function, which is
separate work, the viewer can decode each patch through that function at
upload and write plain sRGB, and the shader's multiply is then exact. That
changes how highlights are drawn at a gain of 1 as well: with today's response
curves, every level from 207 up on `dino_dog_toy` and from 188 up on
`kerry_park`'s camera 0 would be drawn white.
[colour-model-response-term.md](colour-model-response-term.md#choices-that-can-still-be-overruled)
lists the other curve shapes considered, and
[its limits](colour-model-response-term.md#the-remaining-limits) say where the
present one does not fit. No spec or draft proposes the full function yet.

**Storing the patches in linear light is not proposed.** 8 bits are too few for
it: every sRGB level up to 6 would round to 0. So it needs 16 bits a channel,
which doubles the bitmap bytes before compression, and a format version change.
Light free of the camera's curve depends on the calibration, so a new
calibration would make the stored bitmaps out of date.
`plain_bitmap_zncc_deficit` and `blur_matched_bitmap_zncc_deficit` are scores
against the stored bitmap's levels and would have to be read again from the
photographs. The stored levels and the colour model's curve already give the
same light.

## Track Table

The columns of the view-direction term, *Dir. term* and *Dir. range*, are built
([track-table.md](../gui/track-table.md)). One more, hidden until chosen in the
*Columns* menu:

| Heading | Column | Kind |
|---|---|---|
| Max. colour res. (stops) | `max_colour_residual_level_stops` | the largest magnitude of the level residual over the point's views |

It sorts largest first.

It differs from every column there is: `TrackTable::compute` takes the
reconstruction alone, and this column needs the photographs. It is read from
the residual cache. Until residuals are computed for the version, its cells
read `…` and the line under the header says that *Compute Residuals* in the
Colour Model panel fills it. Ticking the column does not read every photograph.

## MCP

Under the conventions of [mcp-server.md](../gui/mcp-server.md), with
`camera_image` and `camera_intrinsics` as its words for the two things:

| Tool | Proposed |
|---|---|
| `get_bench_track` | Per observation, `colour_residual`: `null`, or `level_stops`, `chroma_stops`, their uncertainties and `stops_rgb` |
| `get_colour_residuals` (new, read) | The residuals of a page of observations with the two histograms. It starts the operation where the cache has no answer for the version, and waits, as `find_points` does |
| `find_points` | The residual's column. A query that names it while the cache has none is refused with a sentence naming `get_colour_residuals` |

Each bin, mark and box is a named widget, so `get_widgets` lists it and `click`
presses it. The two Track View settings are read and set that way, as *Colour
Correction* is.

## Decisions

The maintainer has decided these.

1. **One panel with sections holds the images, the cameras and the points**,
   rather than a panel for each. The sections are read together, and the
   right-hand group has three tabs already.
2. **The residuals are computed on demand**, not by Calibrate Colour Model and
   stored. A stored value would be out of date after an edit of a keypoint, an
   observation or a normal, would change the file format, and would be one more
   thing for every edit to carry.
3. **The size of a term is the length of its coefficients**, which the
   histogram shows, with the range over the point's views beside it as a Track
   Table column. The length needs only stored values. This is to be revisited
   if most large terms turn out to lie along directions with no view: the range
   should then take the length's place.
4. **The file does not store why a camera's curve was not kept, or the curves'
   standard errors, for this panel.** The Action Log row of the calibration
   gives the reasons. If a person needs them on a file opened later, that is a
   change to the format, to be decided there.
5. **Large populations are binned by the existing bin rule over the 1st to 99th
   percentile, with counted end bins.** Over the full range, one far value puts
   nearly every point in one bin.
6. **The picture of the term is in Track View**, not in the Colour Model panel.
   It is about one point, its marks are that panel's rows, and hovering between
   the two is the use of it.
7. **The shade's zero is the mean over the views**, not the reference view. The
   mean exists for every point with views.
8. **A double-click on the Scene tree's row raises the panel**, with the new
   row in G2's table. Without it, only the Panels menu would raise the panel.
9. **The 3D view's *View Direction* box is off when the viewer starts.** With
   it on, the patches show a prediction in place of their stored colours.
10. **The 3D view holds the term within its range over the point's own views.**
    Without that, a patch goes on changing at directions no photograph shows,
    by several stops at the largest terms.
11. **The points drawn as dots do not take the term.** They would need a
    direction recorded with each point's colour, and a dot is small enough that
    its brightness is hard to follow.

## Build order

Each step is a pull request that is useful without the ones after it.

1. The panel, the Scene tree's row and the Images section, with the histogram
   code moved where both panels call it; `get_colour_model` and
   `get_colour_records`. Built.
2. The Cameras section. Built.
3. The term's size and range as Track Table columns and in `get_point`, and the
   Points section. Built.
4. The 3D view's *View Direction* box, with its HUD control and its
   `patch_view_direction` field. Built.
5. The picture of the term in Track View, its marks filled in one plain colour,
   and the *View Direction* box.
6. The core residual function and its binding, the *Colour* column in Track
   View, and the marks filled by what each view shows.
7. The operation over the whole reconstruction, its cache, the Residuals
   section, the residual's Track Table column and `get_colour_residuals`.
