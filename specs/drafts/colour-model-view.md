# The Colour Model Panel, and the Colour Model in Track View and the 3D View

**Status:** Draft. Nothing here is built. The colour model, its calibration
and its storage are, and so are the *Colour Correction* boxes of Track View and
of the 3D view's HUD.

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
[gui/patch-rendering.md](../gui/patch-rendering.md),
[gui/viewport-hud.md](../gui/viewport-hud.md),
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
histograms, three additions to Track View for the point it shows, and a display
setting of the 3D view that brightens or darkens each patch by its
view-direction term as the user orbits.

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
  since the file holds neither ([decision 4](#decisions)).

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

## The 3D view

This draft proposes that the 3D view can draw each patch at the brightness its
point's view-direction term gives for the viewer's own position, so that the
patches brighten and darken as the user orbits. It needs only the stored
coefficients, the cameras' positions and the position of the 3D camera's eye:
no photograph and no residual.

**What is drawn.** The light of every texel of the patch is multiplied by one
gain, the same for the three channels:

```
d_eye = unit direction from the patch centre to the 3D camera's eye
d_ref = unit direction from the patch centre to the reference photograph's camera centre
lo, hi = the smallest and largest b · d_j over the point's calibrated views and d_ref
gain  = 2^( clamp(b · d_eye, lo, hi) − b · d_ref )
```

`b · d` is the term as
[the format defines it](../formats/sfmr-file-format.md#the-view-direction-term):
`b_u d_u + b_v d_v + b_n d_n`, in stops, with the direction taken along the
patch's unit `u`, unit `v` and outward normal. It applies to both ways a patch
is drawn, the flat square (`fs_main` in
[patch.wgsl](../../crates/sfm-explorer/src/shaders/patch.wgsl)) and the
ray-marched patch surface (`fs_surface`). Both take the direction from the
patch centre, as the fit did, and not from the texel. The gain multiplies the
texel before the node's tint and the patch opacity. It does not touch the
outline, the eraser brush's reds, the depth or the pick id. Only the drawing
changes.

**The gain is 1 at the reference photograph's direction.** The stored bitmap is
the render of the point's reference observation, in that photograph's own
colours, with no view-direction term applied
([patch-rendering.md § Colour Correction](../gui/patch-rendering.md#colour-correction)),
so it already holds the brightness seen from `d_ref`. With the eye at that
camera's centre, or anywhere on the line from the patch through it, the patch
is drawn as it is without the gain. The HUD's *Colour Correction* takes out the
photograph's exposure, colour balance and vignetting and not the direction, so
the zero is the same with it on. The gain does not need the reference
photograph to be calibrated, since its exposure multiplies every texel of the
bitmap alike and is in no direction.

**How far the gain can go.** `b · d` is linear in a unit direction, so without
the clamp its change from the reference is at most the length of `d_eye −
d_ref` times the size of the term, and so at most twice the size. That can be
large: on `seattle_backyard` one coefficient has a standard deviation of 0.98
stops between points
([colour-model.md § The view-direction terms in the fit](../core/reconstruction/colour-model.md#the-view-direction-terms-in-the-fit)),
so a term of 0.98 on each of the three axes has a size of 1.7. It could change
a patch surface seen from behind by 3.4 stops, a factor of ten, and a flat
square, which is seen only from in front, by 3.1, at a direction no photograph
was taken from. The term says nothing of such directions. The clamp therefore
holds the term within the values it takes over
the point's own views, whose width is the term's *range over the views*
([§ Points](#points)), as the vignetting curve is held past its covered radius.
It is read from each point's data and has no constant to choose. It limits the
brightness and not the direction: a direction far from every view can still
give a value inside the range, which nothing has checked.

**Where nothing changes.** The gain is 1 for:

- a point with no term, which includes every point at infinity;
- a point whose reference observation is `-1`, since its bitmap is not the
  render of one of its observations and there is no `d_ref`. *Colour
  Correction* leaves the same patches as stored.

**Directions behind the patch.** A flat square is not drawn from behind, apart
from the outline of a highlighted one, so `d_n > 0` wherever its texels show. A
patch surface is drawn from every side, since a steep part of it can face an
eye that is behind the square; the same formula and the same clamp hold there.
An eye exactly at the patch centre takes the normal as its direction.

**The projection.** The 3D camera has a perspective projection and no
orthographic one, so the direction is always the one to the eye. A change of
the field of view changes no gain. Looking through a calibrated photograph's
camera, each patch that photograph observes has the brightness its term
predicts for that photograph's direction.

**The control.** A check box *View Direction* after *Colour Correction* in the
[HUD's Patches section](../gui/viewport-hud.md#sections), with the name of
Track View's box for the same term. The two HUD boxes are independent, and with
both on the gain multiplies the corrected texel. It is one entry of
`viewer_3d::display::Field`, stored in `AppState::patch_view_direction`,
recorded as `View Direction on` or `off`, and read and written over MCP as
`patch_view_direction`. Like the other HUD settings it lasts for the session
and is not saved. This draft proposes it **off by default**: it draws a
prediction in place of the stored colours, it changes how every patch with a
term looks, and with it on two screenshots from different positions differ in
brightness as well as in viewpoint. Where no point has a term the box stays
enabled and changes nothing, as *Colour Correction* does with no calibrated
image, and its hover text says so.

**What is uploaded.** The shader has the frame's `u` and `v` half-vectors and
the centre per patch, and the eye as `PatchUniforms::camera_pos`. It lacks the
following:

- **Per patch, six `f32`**: the three coefficients, `b · d_ref`, `lo` and `hi`,
  all zero where the gain is 1. They join `PatchInstance`, which is 64 bytes
  now, and add 24 bytes a patch, 2.4 MB at 100,000 patches. `d_ref` and the
  `d_j` are computed on the CPU, by the rule of the calibration's
  `direction_to_camera`
  ([direction_term.rs](../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/direction_term.rs)),
  in one pass over the observations of the points with a term. The surfel
  pipelines use 14 vertex attributes of wgpu's default limit of 16, and these
  fill the two that are left (a `Float32x4` and a `Float32x2`).
- **Per frame, one flag** in `PatchUniforms`: the box.

The vertex stage computes the gain, after the node's transform, and passes it
flat to the fragment stage. The instances are uploaded whether or not the box
is ticked, so ticking it and orbiting write nothing but the uniforms.

A calibration, a drop of the model and any other bulk edit give the node a new
base, and a new base rewrites its instances while it keeps the bitmap atlas
where the bitmaps are the same
([document-model.md § Change detection by identity](../gui/document-model.md#change-detection-by-identity)).
So a changed term costs one instance buffer and no texel. A point edit rewrites
only the overlay's additions, whose instances carry their own points' values.
While a camera model proposal's preview moves a patch, `d_eye` is taken from
the centre as drawn, and `b · d_ref`, `lo` and `hi` stay those of the stored
position.

**The points drawn as dots** keep their stored colour. A point's colour does
not record the direction it was seen from, so there is no `d_ref` to measure
from ([question 3](#open-questions-on-the-3d-view)).

**The other proposal for these patches.**
[view-direction-term-stored.md § Part A](view-direction-term-stored.md#part-a-reading-the-stored-terms) proposes
that *Colour Correction* bring each patch to the mean direction of its views,
to make neighbouring patches match. That is a fixed direction and this is the
eye's. If both are built, a patch that *Colour Correction* has brought to `d̄`
takes `b · d̄` in place of `b · d_ref` here, so that the term is not counted
twice.

### Linear light and stored levels

- **The file** holds the reference photograph's own 8-bit levels, as its camera
  encoded them: the render samples the photograph and copies the sampled levels
  (`bitmap_from_tile` in
  [stored_bitmap.rs](../../crates/sfmtool-core/src/patch/stored_bitmap.rs)).
  They are neither linear light nor corrected by the colour model.
- **The renderer** holds them in an `Rgba8UnormSrgb` texture. A read applies
  the plain sRGB decode, the shader works on the result, and the
  `Rgba8UnormSrgb` colour target applies the sRGB encode. With *Colour
  Correction* on, the texels are rewritten first, but encoded again through the
  patch's own camera's response, so they are still levels as that camera stores
  them.
- **So the shader's value is** `E · w_k(m)`: the light `E` the camera recorded
  times its [response](../core/reconstruction/colour-model.md#the-response) at
  the pixel's brightest level `m`. `w_k` is 1 at and below level 128, and at
  every level for a camera with no calibrated response.

The displayed light therefore changes by exactly the gain. For a camera with no
calibrated response, and wherever the texel's level is at most 128 both before
and after, the result is also what the camera would have stored for light
changed by the gain. Elsewhere it differs from that by the change of `log2 w_k
= b_k q²` between the two levels. (`b_k` is the camera's response coefficient,
not the point's term.) That difference is never more than `|log2 w_k|` at the
covered level and, for a `b_k` below zero, always less than the gain. At the
worst level, for the responses a calibration fits on copies of two ground
truths, which hold none as checked in
([colour-model.md § The held-out leftover](../core/reconstruction/colour-model.md#the-held-out-leftover)):

| Camera | `b_k`, covered level | Gain ±0.3 stops | Gain ±1 stop | Limit for any gain |
|---|---|---|---|---|
| `dino_dog_toy` | −1.788, 236 | 0.19 stops | 0.59 stops | 1.29 stops |
| `kerry_park` second, camera 0 | −4.488, 227 | 0.24 stops | 0.77 stops | 2.73 stops |

With these cameras the shader changes a highlight by more than the camera would
have. The worst case for one stop darker on `kerry_park` is a texel at level
227: the camera would store 212 and the shader shows 167. For 0.3 stops darker
it would store 223 and the shader shows 207. A gain that takes a channel past
white is drawn white, as *Colour Correction* draws it.

**Decided by the maintainer: this difference is accepted for now, and the
viewport moves to plain sRGB when the colour model has a solved transfer
function.** So the stored bitmap format does not change, and the gain is
multiplied in the fragment shader on the sRGB-decoded texel.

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

### Open questions on the 3D view

1. **Is the box on or off when the viewer starts?** Recommended: off, for the
   reasons above. On would show the lighting change without a click.
2. **Is the term held within its values over the point's views?** Recommended:
   yes. Without it a patch goes on changing at directions no photograph shows,
   by several stops at the largest terms.
3. **Do the dots take the term too?** Recommended: no. They would need a
   direction recorded with each point's colour, and a dot is small enough that
   its brightness is hard to follow.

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
| `get_viewer_3d_display`, `set_viewer_3d_display` | `patch_view_direction`, a boolean: the 3D view's *View Direction* box |

`show_panel`, `hide_panel`, `screenshot` and `get_window_layout` take the panel
name `colour_model`. Each bin, mark and box is a named widget, so `get_widgets`
lists it and `click` presses it. The two Track View settings are read and set
that way, as *Colour Correction* is.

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

## Build order

Each step is a pull request that is useful without the ones after it.

1. The panel, the Scene tree's row and the Images section, with the histogram
   code moved where both panels call it; `get_colour_model` and
   `get_colour_records`.
2. The Cameras section.
3. The term's size and range as Track Table columns and in `get_point`, and the
   Points section.
4. The 3D view's *View Direction* box, with its HUD control and its
   `patch_view_direction` field. It takes the term's values over the views from
   step 3 and needs nothing else of the steps before it.
5. The picture of the term in Track View, its marks filled in one plain colour,
   and the *View Direction* box.
6. The core residual function and its binding, the *Colour* column in Track
   View, and the marks filled by what each view shows.
7. The operation over the whole reconstruction, its cache, the Residuals
   section, the residual's Track Table column and `get_colour_residuals`.
