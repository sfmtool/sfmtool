# The Colour Model Panel

A photograph's colours depend on its exposure, its white balance and its lens as
well as on the scene. A reconstruction's colour model holds, for each image, how
much brighter it is than the others and in which channels, and for each camera
how it darkens toward its corners and how it stores its highlights, so that the
colours of different photographs can be compared. For each point it holds how the
brightness changes with the direction the point is seen from. The Colour Model
panel of SfM Explorer shows the images' numbers as a table and as histograms, the
cameras' curves as plots and the points' numbers as a histogram, so that a person
can see which images are far from the rest, how well each image's numbers are
known, what each camera does to its colours, and which points change most between
views.

## What the panel follows

The panel is `Tab::ColourModel`, titled **Colour Model**, wire name
`colour_model`. It is
[colour_model_panel.rs](../../crates/sfm-explorer/src/colour_model_panel.rs)
(`ColourModelPanel`: the drawing, and what the pointer did, which the dock
applies in `TabContext::apply_colour_model_response`), with the *Cameras*
section in
[colour_model_panel/cameras.rs](../../crates/sfm-explorer/src/colour_model_panel/cameras.rs),
the *Points* section in
[colour_model_panel/points.rs](../../crates/sfm-explorer/src/colour_model_panel/points.rs)
and the numbers in
[colour_model_panel/figures.rs](../../crates/sfm-explorer/src/colour_model_panel/figures.rs),
which the MCP tools `get_colour_model` and `get_colour_records` read too.

It takes the name of what it shows, as *Camera Intrinsics* does, because the two
panels named *View* each show one focused item, and this one shows a part of the
whole reconstruction. It shows the selected reconstruction, at the version at
the cursor, and with none loaded reads `No reconstruction loaded`. Its home is
the group of Track View, Measurement View and Camera Intrinsics, behind them
([panel-layout.md](panel-layout.md#home-positions)).

Everything it shows is stored in the reconstruction
([core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)),
so it opens no file. The figures are computed once for a version and kept until
the panel shows another (`(ReconId, document_serial)`).

It shows the images' records, the cameras' curves and the sizes of the points'
view-direction terms. It does not show how far each view is from what the model
predicts; a section for that is proposed in
[drafts/colour-model-view.md](../drafts/colour-model-view.md), and nothing in
the panel stands in for it.

## The Scene tree's row

Each reconstruction has one row for its colour model, directly under its Camera
Intrinsics group ([scene-graph.md](scene-graph.md#tree-rows)). Its double-click
raises this panel.

## Header

```
kerry_park · 48 of 48 images calibrated
held-out leftover R 0.162, G 0.162, B 0.183 stops
```

The first line is the reconstruction's label and how many of its images are
calibrated. The second is the held-out leftover per channel of the last joint
calibration, which its hover text explains.

**With no image calibrated**, as in the identity model every reconstruction
starts with, the header is `No image is calibrated.`, followed by the count of
cameras with a calibrated response where the model holds one. A line under it
says how to calibrate, naming *Calibrate Colour Model*, and there is no section.

## Images

A section that can be collapsed and starts open, under the header. It has the
histograms, then the table.

### The table

One row per image. The headings stay at the top of the panel while the rows
scroll under them, and only the rows on screen are laid out.

In a panel narrower than the table, only the table scrolls sideways: the
header, the *Connected set* dropdown, the histograms and the *Cameras* and
*Points* sections stay where they are, and the sideways scroll bar is at the
bottom of the panel.
*Img* and *Name* are pinned at the panel's left edge, as the Track Table's Point
column is
([track-table.md](track-table.md#what-it-shows)), and the other columns pass under
them, so each row still says which image it is. In a panel too narrow to show
the widest of the other columns beside them, one under 306 px wide, *Name*
scrolls with the rest and *Img* alone is pinned.

| Column | Content |
|---|---|
| Img | the image's index |
| Name | the image's name, shortened in its middle to fit; the row's hover text gives it whole |
| Exposure | the exposure offset and its standard error, `+0.423 ± 0.005`, in stops |
| R, G, B | the three channel offsets in stops, which sum to zero |
| ± | the one standard error that holds for each channel offset |
| Set | the image's connected set, by the number the calibration gave it; shown only where there is more than one |

Three decimals, because a calibration's standard errors are a few thousandths
of a stop to a few hundredths, and two would print many of them as zero.

An image that is not calibrated, as one added after a calibration is, reads
`not calibrated` in place of its numbers, in the weak text colour, and is in no
histogram. A standard error that is not known reads `-`.

**Order.** The table opens in image order. A click on a heading sorts by the
rule the viewer's tables share
([table_sort.rs](../../crates/sfm-explorer/src/table_sort.rs),
[track-table.md](track-table.md)). *Exposure* sorts by the distance from the
mean of the image's connected set, the farthest first, so the images that differ
most from the rest come first; the distance is from the set's own mean because
exposures of two sets cannot be compared. *±* also puts the largest first, and
the other columns start increasing. An image with no value in the column is last
in either direction.

### The histograms

Four, each under its title: the exposure offsets, and the offsets of each
channel. They stand four across where each has at least 96 px, two across where
that fits, and otherwise one, and none is wider than 180 px.

**They are of one connected set.** The exposure of one set relative to another
is unknown, so a histogram over two sets would show a difference that means
nothing. Where there is more than one set, a *Connected set* dropdown above the
histograms chooses which, listing each as `Set 0, 45 images`. It starts with the
set that has the most images. The choice is panel state, kept for the
reconstruction it was made in.

The drawing, the bins and the tooltips are those of the Camera Intrinsics
panel's histograms ([camera-intrinsics.md](camera-intrinsics.md#2-parameters)),
from the same code,
[histogram.rs](../../crates/sfm-explorer/src/histogram.rs). Two parts of it
matter most here:

- **The marks.** The bin that holds the selected image is outlined, and the bin
  that holds the image hovered in any panel has a brighter bar with a
  translucent band behind it. The outline and the band span the height of the
  plot, so they show on a bin of one image, whose bar can be a pixel tall.
- **Over 400 values**, the count at which `⌈√n⌉` reaches the limit of 20 bins,
  one far value over the whole range would put nearly every other in one bin.
  The bins then divide the range from the 1st to the 99th percentile, 20 to
  that range before the width is rounded, and the two-standard-deviation bounds
  do not extend it. The values past either end are counted in one **end bin**
  there. It is drawn as wide as the others with `<` or `>` under it in place of
  a tick, its name and tooltip read `exposure offset below −0.4 stops` or
  `exposure offset 0.6 stops or more`, and the mean, the bounds and zero are
  drawn only where they lie on the axis between the end bins. Where the two
  percentiles are equal, as when nearly every value is the same, the whole range
  is binned as for fewer values.

## Cameras

A section under *Images* that can be collapsed and starts open. It has one block
per camera, in the cameras' order:

```
Camera #0 · SFMTOOL_FISHEYE
Vignetting: kept, to radius 0.73      Response: calibrated, to stored level 236
[plot]                                [plot]
```

The two plots stand side by side where each has at least 220 px, which holds the
longest of the lines above them, and otherwise the response stands under the
vignetting. The lines above the plots are farther below the title than egui's
`interact_radius`, the distance within which a button takes the pointer, so none
of a line's height acts as the title. Only the blocks on screen are drawn, since
a reconstruction can have a camera for every image.

The plots are drawn with the code of the Camera Intrinsics panel's projection
plot ([camera-intrinsics.md](camera-intrinsics.md#4-projection-plot)), shared in
[plot.rs](../../crates/sfm-explorer/src/plot.rs), and are as tall as its
residual. The values are core's, from `CameraVignetting::log2_gains` and
`CameraResponse::log2_gain`
([core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md#the-model)).

| | Vignetting | Response |
|---|---|---|
| x | the normalised radius, 0 at the image centre and 1 at a corner | the pixel's brightest stored value, 0 to 255 |
| y | `log2 v`, in stops | `log2 w`, in stops |
| Lines | one per channel, named `R`, `G` and `B` at its end, so that colour is not the only thing that tells them apart | one, since the response is the same for the three channels |
| Labelled rules | `covered 0.73`, the covered radius | `start 128`, where the curve starts, and `covered 236`, the covered level |

- **Past the covered radius, or the covered level, a line is dotted.** The model
  keeps the curve at its value there, since almost no observation reaches that
  far. Each line has a sample at the end of the range, so it is solid exactly up
  to the rule. The other samples are at 128 radii, as many as the projection
  plot has angles, and at each stored value.
- **The y range** is that of the plot's own lines and always includes zero, as
  that of the projection plot's residual does. So two cameras' plots can differ
  in scale, and the tick labels have as many decimals as the step between them
  needs.
- **The names.** The covered range's stands at the top of the plot where the
  curves are below zero at the end of that range, and at the bottom otherwise,
  and `start 128` at the other edge, so that they cover little of a curve. The
  channels' names are moved apart where they would overlap.

**Kept or not.** The line above a plot reads `Vignetting: kept, to radius 0.73`
or `Vignetting: not kept`, and `Response: calibrated, to stored level 236` or
`Response: not calibrated`. A response has a stored status. A vignetting has
none: it is not kept where it has no gain at any radius
(`CameraVignetting::is_zero`), so a camera with no calibrated image reads the
same as one whose vignetting a calibration did not keep. A curve that is not
kept is the zero line of its plot, from −1 to 1 stop, with no rule. The covered
radius or level the file may hold for such a camera is not shown, since no curve
ends there; `get_colour_model` gives it.

The hover text of the line says what the curve is, and for a curve that is kept
its value at the covered radius in each channel, or at the covered level. The
file holds neither the reason a curve was not kept nor the curves' standard
errors, so the panel shows neither. The Action Log row of a calibration made in
the session gives the reasons
([edits/calibrate-colour-model.md](edits/calibrate-colour-model.md)).

## Points

A section under *Cameras* that can be collapsed and starts open:

```
316 with a view-direction term · 64 without
12 of those without have fewer than 4 views of calibrated images
Size of the term, stops
[histogram]
A point with few views has a small term partly because the fit draws its
coefficients toward zero.
[List in Track Table]
```

A point's view-direction term says how many stops brighter or darker its patch
is from each direction. Its **size**, the length of its three coefficients, is
the most it brightens or darkens the patch by from any one direction
([core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md#the-view-direction-terms)).
The histogram is of the sizes, since they are stored; how much of a term the
photographs show is its range over the views, a column of the Track Table.

- **The first line** counts the points that have a term, one fitted at zero
  among them, and those that have none.
- **The second line** counts those that have none because fewer than the stored
  `min_views` of their views are of calibrated images. A point that could have
  no term whatever its views, as one at infinity, is not counted
  (`PointSet::can_have_view_direction_term`), and the hover text names the
  other reasons a point has none. The line is absent where the count is zero,
  and where the model holds no `min_views`, which it stores with the terms.
- **The histogram** is drawn as [those of the images](#the-histograms) are, up
  to 180 px wide, with the same bins, end bins and marks, for the point selected
  or hovered in any panel. The bound two standard deviations below the mean is
  drawn only where it is not below zero, since no size is.

With no term there is no histogram, note or control. The section has no list of
points: the Track Table lists, filters and selects them, and dims the rest in
the 3D view.

## Gestures

By the [interaction rules](interaction-rules.md):

- **Click a row or a bin**: G1 for an image, through `AppState::click_image`. A
  bin selects its first image by value, and further clicks step through the bin.
- **Double-click a row**: G2, camera view through the image.
- **Right-click a row**: G3 and G8, the image menu (`image_menu::show`). As it
  opens, the viewer looks for the node's index files, which *Resect Image* goes
  by ([sift-index.md](sift-index.md#when-it-is-looked-for-again)).
- **Hover a row or a bin**: G6. It sets the hovered image, for a bin the one a
  click would select, and clears the hovered point. The row of an image selected
  or hovered elsewhere is drawn so here.
- **Click a camera's title**: G1 for a camera, through
  `AppState::click_camera`. The title of the selected camera is drawn as
  selected, and since a selected image selects its camera, so is the title of
  the selected image's.
- **Double-click a camera's title**: G2, frames the camera's images in the 3D
  view, as its row in the Scene tree does (`TabContext::zoom_to_camera`).
- **Hover a camera's title or plots**: G6. No panel hovers a camera, so this
  clears both hovers and marks nothing.
- **Click a bin of the points' sizes**: G1 for a point, through
  `AppState::click_point`. It selects the bin's first point by size, and further
  clicks step through the bin in order of size.
- **Hover such a bin**: G6. It sets the hovered point to the one a click would
  select, and clears the hovered image.
- **A heading and the dropdown** are controls (G10), and so is **List in Track
  Table**. It sets the Track Table's query to the bin last clicked, or to every
  point with a term while no bin has been clicked, sorted by *Dir. term* with
  the largest first, and raises that panel through `AppState::show_panel_beside`
  once the frame has the dock back (`ColourModelPanel::take_term_list`)
  ([track-table.md](track-table.md#the-query-is-panel-state) says what it does
  to the rest of the query). That table scrolls sideways where it has to, so
  that the whole of *Dir. term* is in view. The control's hover text says which
  points it lists. The Track Table's bounds include both ends, while a bin
  leaves out its upper edge. So where the next bin holds a size exactly on that
  edge, the maximum set is the largest size in the clicked bin
  (`Histogram::inclusive_bounds`). The bin is forgotten when the panel shows
  another version, since its bins are others.

A selection made in another panel scrolls to its row once, where the row is not
already on screen. A click in this panel never scrolls it: a click on a bin
would otherwise move the bin away from the pointer that is stepping through it.
A selected camera's block is not scrolled to: selecting an image selects its
camera too, and the panel would have two places to go.

## On the wire

`get_colour_model` reports the header's figures, each camera's curves as the
model stores them, which are their coefficients and covered ranges, the counts
of the *Points* section, and the histograms, `edges` and `counts` as the panel
bins them, of the images for every connected set and of the terms' sizes;
`get_point` gives a point's own term; `get_colour_records` lists the table's rows
([mcp-server.md](mcp-server.md#get_colour_model--get_colour_records)). Each row,
heading, bin and camera title is a widget with a name, `Image #3
images/IMG_0003.jpg`, `Sort by Exposure`, `exposure offset 0.2 to 0.4 stops: 3
images`, `Camera #0 · SFMTOOL_FISHEYE`, `view-direction term size 0.5 to 1.0
stops: 12 points`, `List in Track Table`, so `get_widgets` lists it and `click`
presses it.

## Testing

Headless, in
[colour_model_panel/tests.rs](../../crates/sfm-explorer/src/colour_model_panel/tests.rs):
the figures of images with and without a record and a known error, and the
connected sets' order; the identity model's two lines and no row; the header and
the cells; the order for each kind of heading, with the uncalibrated image last;
one connected set at a time and the dropdown; a row's click, double-click and
Ctrl double-click, and a right click, which reports the menu opening on that
frame alone; a click on a greyed entry of that menu, which leaves it up, and on
a live one, which closes it; a click on a bin that leaves the scroll alone, and a selection
made elsewhere that moves it once; a sideways scroll in a narrow panel, which
moves the numbers' columns and nothing else, and one in a panel that pins *Img*
alone; the bins and rows of the selected and the
hovered image, marked, and no others; and a new version's figures. Of the
cameras: a camera with both curves beside one with neither, the lines solid to
the covered range and dotted past it, and the names; a title's click,
double-click and Ctrl double-click; the hover text of the lines above the plots,
and a click on one, which selects nothing; the plots side by side and stacked,
which a sideways scroll does not move; and only the blocks on screen drawn. Of
the points, in
[colour_model_panel/tests/points.rs](../../crates/sfm-explorer/src/colour_model_panel/tests/points.rs):
the counts, with a term fitted at zero, a deleted point, a point at infinity and
no term at all; the bins; the section's text; a bin's clicks in order of size and
the hover before each; the marks; and what *List in Track Table* asks for with
no bin clicked, after a click on each of two bins, and on another
reconstruction. The curves' samples and the names' heights are tested in
[cameras/tests.rs](../../crates/sfm-explorer/src/colour_model_panel/cameras/tests.rs).
The histogram's
own tests, the end bins and the two marks among them, are in
[histogram/tests.rs](../../crates/sfm-explorer/src/histogram/tests.rs). The
dock's side is in
[dock/tests.rs](../../crates/sfm-explorer/src/dock/tests.rs), and `ui_basic`
raises the panel from the Scene tree's row in a real window, and clicks *List in
Track Table* there, which brings the Track Table to the front.
