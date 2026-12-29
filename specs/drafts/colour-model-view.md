# The Track Table's Colour Residual Column

**Status:** Draft. The Colour Model panel, its Images, Cameras, Points and
Residuals sections, the Scene tree's row, `get_colour_model`,
`get_colour_records` and the operation *Compute colour residuals* with its cache
are built and described in
[gui/colour-model-panel.md](../gui/colour-model-panel.md), and
`get_colour_residuals` in
[gui/mcp-server.md](../gui/mcp-server.md#get_colour_residuals). The size and
the range of a point's view-direction term, as two Track Table columns and in
`get_point`, are described in
[core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md#the-view-direction-terms)
and [gui/track-table.md](../gui/track-table.md), the 3D view's *View
Direction* box in
[gui/patch-rendering.md](../gui/patch-rendering.md#view-direction), and Track
View's *View Direction* box, picture of the term and *Colour* column, which
shows the residual of each view of the track there, in
[gui/track-view.md](../gui/track-view.md#view-direction). The function that
reads a view's residual and its Python binding are built and described in
[core/reconstruction/colour-residual.md](../core/reconstruction/colour-residual.md).
What is not built is the Track Table's column of the residuals, the same column
in `find_points`, and what § "The 3D view" says.

Amends: [gui/track-table.md](../gui/track-table.md). If built, it also changes
[gui/patch-rendering.md](../gui/patch-rendering.md),
[gui/mcp-server.md](../gui/mcp-server.md),
[gui/colour-model-panel.md](../gui/colour-model-panel.md) and
[core/analysis/track-table.md](../core/analysis/track-table.md).

## Purpose

A reconstruction's colour model says how much brighter each photograph is than
the others and in which channels, how each camera darkens toward its corners
and stores its highlights, and how the brightness of each point's patch changes
with the direction it is seen from
([core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)).
SfM Explorer shows these in the Colour Model panel. How far each view is from
what the model predicts for it, its colour residual
([core/reconstruction/colour-residual.md](../core/reconstruction/colour-residual.md)),
it shows for one point in Track View and for the whole reconstruction as two
histograms in the panel's
[*Residuals* section](../gui/colour-model-panel.md#residuals), which a person
fills with *Compute Residuals*. A person can step through the views of a bin,
but cannot list the points whose views differ most, or bound them together with
the Track Table's other columns.

This draft proposes a Track Table column for that, read from the same values and
named by `find_points` too.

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
the [colour residual cache](../gui/colour-model-panel.md#computing-them), whose
views are in order of their point. Until residuals are computed for the version,
its cells read `…` and the line under the header says that *Compute Residuals*
in the Colour Model panel fills it. Ticking the column does not read every
photograph.

## MCP

Under the conventions of [mcp-server.md](../gui/mcp-server.md), with
`camera_image` and `camera_intrinsics` as its words for the two things:

| Tool | Proposed |
|---|---|
| `find_points` | The residual's column. A query that names it while the cache has none is refused with a sentence naming `get_colour_residuals` |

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
   and the *View Direction* box. Built.
6. The core residual function and its binding, the *Colour* column in Track View,
   and the marks filled by what each view shows. Built.
7. The operation over the whole reconstruction, its cache, the Residuals
   section and `get_colour_residuals`, all built, and then the residual's Track
   Table column and that column in `find_points`, which are not.
