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
views. When asked, it also reads the photographs and shows how far each view of
each point is from what the model predicts for it.

## What the panel follows

The panel is `Tab::ColourModel`, titled **Colour Model**, wire name
`colour_model`. It is
[colour_model_panel.rs](../../crates/sfm-explorer/src/colour_model_panel.rs)
(`ColourModelPanel`: the drawing, and what the pointer did, which the dock
applies in `TabContext::apply_colour_model_response`), with the *Cameras*
section in
[colour_model_panel/cameras.rs](../../crates/sfm-explorer/src/colour_model_panel/cameras.rs),
the *Points* section in
[colour_model_panel/points.rs](../../crates/sfm-explorer/src/colour_model_panel/points.rs),
the *Residuals* section in
[colour_model_panel/residuals.rs](../../crates/sfm-explorer/src/colour_model_panel/residuals.rs)
and the numbers in
[colour_model_panel/figures.rs](../../crates/sfm-explorer/src/colour_model_panel/figures.rs),
which the MCP tools `get_colour_model` and `get_colour_records` read too.

It takes the name of what it shows, as *Camera Intrinsics* does, because the two
panels named *View* each show one focused item, and this one shows a part of the
whole reconstruction. It shows the selected reconstruction, at the version at
the cursor, and with none loaded reads `No reconstruction loaded`. Its home is
the group of Track View, Annotation View and Camera Intrinsics, behind them
([panel-layout.md](panel-layout.md#home-positions)).

The images' records, the cameras' curves and the sizes of the points'
view-direction terms are stored in the reconstruction
([core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)),
so showing them opens no file. Their figures are computed once for a version and
kept until the panel shows another (`(ReconId, document_serial)`). How far each
view is from what the model predicts is not stored: the
[*Residuals*](#residuals) section shows it once a person has asked for it to be
computed, and the Track Table then has each point's largest in a column
([track-table.md](track-table.md#the-colour-residual-column)).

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
says how to calibrate, naming the entry *Calibrate Colour Model...*, and there is no section.

## Images

A section that can be collapsed and starts open, under the header. It has the
histograms, then the table.

### The table

One row per image. The headings stay at the top of the panel while the rows
scroll under them, and only the rows on screen are laid out.

In a panel narrower than the table, only the table scrolls sideways: the
header, the *Connected set* dropdown, the histograms and the *Cameras*, *Points*
and *Residuals* sections stay where they are, and the sideways scroll bar is at
the bottom of the panel.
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

## Residuals

A section under *Points* that can be collapsed and starts open, with its button
on the line of its heading:

```
▾ Residuals   [Compute Residuals]
23102 of 23432 views with a residual
Level, stops        Chroma, stops
[histogram]         [histogram]
 | ||  |             ||  |  |
Point #812: 5 of its 5 views have a residual
```

(The numbers are illustrations.) A view's **colour residual** is what its
photograph shows of the point's patch less what the colour model predicts for it
from the point's views, in stops. Its **level** is the mean over the three
channels, positive where the photograph is brighter, and its **chroma** how far
the channels depart from that mean, never negative
([core/reconstruction/colour-residual.md](../core/reconstruction/colour-residual.md)).

### Computing them

**The button** starts `Compute colour residuals`, which reads the residual of
every view of every point of the version at the cursor
([background-tasks.md](background-tasks.md#two-queues)). It decodes every
calibrated photograph and renders every view, so it is a cancellable task on the
slow queue and never starts by itself. It pushes no version and locks no node,
so it also runs while an edit of the node does. It is not refused by an answer
already there: a photograph on disk can have changed, and the button computes
the residuals again. A version with an overlay is materialised first, on the
worker, and the residuals keep the version's own point indexes.

The time grows with the number of views. The 23,432 views and 85 photographs of
`dino_dog_toy` take about a second while the photograph cache has room for the
photographs, and 24 to 29 seconds with a cache of 1 MB, where their tiles are
decoded again and again. A cancel is checked before each view, and the task ends
about 0.03 s after it.

**The answer** is kept in the colour residual cache, `AppState::colour_residuals`
([colour_residuals.rs](../../crates/sfm-explorer/src/colour_residuals.rs)),
under `(ReconId, document_serial)`, and is not written to the file. What bounds
its memory is that a node has one answer, that of the run that landed last, as
it has one track table: about 80 bytes a view, 48 for the view and 16 in each of
two histograms, which is 1.9 MB for the 23,432 views of `dino_dog_toy` and
160 MB for 2 million. The largest level of each point, which the Track Table's
column shows, takes 8 bytes a point more. An edit does not drop it, and closing
the node does.

What the section shows under its heading:

| State | Shown |
|---|---|
| Nothing computed for the reconstruction | `Not computed` |
| A run for this version under way | `Computing · 6% · images 10/85` while it reads the photographs, then `Computing · 64% · points 336/1243`; or the phase it is in while it has reported no share, or `Waiting to compute` behind another task, with a **Cancel** button; the section's button is greyed |
| Computed for this version | the counts, the histograms and the ticks |
| Computed for another version | `Computed for v4; the reconstruction is at v5` |
| Residuals cannot be computed: the reconstruction stores no keypoints | the reason, with the button greyed |

So after an edit the section names the version its answer is of, and an undo to
that version shows it again. A bench step keeps the document serial and so
keeps the answer, as does a run of an op that leaves the reconstruction
unchanged. A run that lands after the version has moved is kept for the
version it read, unlike a *Find points*, since it has read every photograph and
is right for that version. A second request for a version whose run is under way
starts none.

With no image calibrated there is no section, as there is no other.

### What is drawn

- **The first line** counts the views that have a residual. Its hover text
  counts those that have none by reason: the image is not calibrated, its
  photograph cannot be read, the point has no patch, fewer than two of the
  point's views are of calibrated images, or no texel could be compared. They
  are in no histogram.
- **The histograms** are of the level and of the chroma in stops over every view
  with a residual, drawn as [those of the images](#the-histograms) are, with the
  same bins, end bins and marks. They stand side by side where each has at least
  96 px. The chroma's bound two standard deviations below the mean is drawn only
  where it is not below zero, since no chroma is. The marked bins are those of
  the selected point's view in the selected image and in the hovered image.
- **The ticks**, a row under each histogram, are the selected point's views at
  their values. A value in an end bin has its tick in the middle of that bin.
  The tick of the selected image is thicker and in the strong text colour, and
  that of the hovered image is thicker. Each tick takes the pointer over a range
  of its own, up to 6 px either side of it, and at least 3 px wide where the row
  has room, so ticks at one place are each reached.
- **The last line** says how many of the selected point's views have a
  residual. Its hover text says that **with few views a residual is smaller than
  the same error gives with many**, since each view is one of those it is
  compared with
  ([colour-residual.md](../core/reconstruction/colour-residual.md#the-stated-uncertainty)).
  A bin's tooltip has the number of views beside each view it lists, and a
  tick's has it with the level and the chroma and the uncertainty stated for
  each.

## Gestures

By the [interaction rules](interaction-rules.md):

- **Click a row or a bin**: G1 for an image, through `AppState::click_image`. A
  bin selects its first image by value, and further clicks step through the bin.
- **Double-click a row**: G2, camera view through the image.
- **Right-click a row**: G3 and G8, the image menu (`image_menu::show`).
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
- **Click a bin of the residuals**: G1 for a view of a point, through
  `AppState::click_view`. It selects the point and the image of the bin's first
  view by value, and further clicks step through the bin. Track View then shows
  the point's track, with the row of that view outlined and on screen
  ([track-view.md](track-view.md#the-observation-table)). A Ctrl-click
  on a view already selected clears the point and keeps the image.
- **Hover such a bin**: G6. It sets the hovered point to that of the view a
  click would select, and clears the hovered image.
- **Click a tick**: G1 for an image, that of the view, through
  `AppState::click_image`. The point stays selected.
- **Double-click a tick**: G2, camera view through the image.
- **Hover a tick**: G6. It sets the hovered image, and clears the hovered point.
- **Compute Residuals** and its run's **Cancel** are controls (G10).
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
([mcp-server.md](mcp-server.md#get_colour_model--get_colour_records)).
`get_colour_residuals` gives a page of the views with their residuals, and the
two histograms, from the cache the section draws from, and starts the run where
it holds none for the version
([mcp-server.md](mcp-server.md#get_colour_residuals)). Each row,
heading, bin, tick and camera title is a widget with a name, `Image #3
images/IMG_0003.jpg`, `Sort by Exposure`, `exposure offset 0.2 to 0.4 stops: 3
images`, `Camera #0 · SFMTOOL_FISHEYE`, `view-direction term size 0.5 to 1.0
stops: 12 points`, `List in Track Table`, `residual level 0 to 0.2 stops: 31
views`, `residual level of images/IMG_0003.jpg: +0.120 stops`, so `get_widgets`
lists it and `click` presses it.

## Testing

Headless, in
[colour_model_panel/tests.rs](../../crates/sfm-explorer/src/colour_model_panel/tests.rs):
the figures of images with and without a record and a known error, and the
connected sets' order; the identity model's two lines and no row; the header and
the cells; the order for each kind of heading, with the uncalibrated image last;
one connected set at a time and the dropdown; a row's click, double-click and
Ctrl double-click, and a right click, which selects nothing; a click on a greyed entry of that menu, which leaves it up, and on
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
reconstruction. Of the residuals, in
[colour_model_panel/tests/residuals.rs](../../crates/sfm-explorer/src/colour_model_panel/tests/residuals.rs):
each state of the section and none with no image calibrated; the button, also
over an answer and greyed; a run's text and its *Cancel*; the counts and both
histograms; a bin's clicks in order of value, also over two views of one image,
and the hover before each; and a tick's place, hover, click and double-click.
The cache, in
[colour_residuals/tests.rs](../../crates/sfm-explorer/src/colour_residuals/tests.rs):
the bins of a case worked out by hand and the end bins; the run over the
calibrated demo scene against core's function, before and after a point is
deleted; the hit or miss on an edit, an undo, a redo, a second reconstruction
and a close; a run that lands after an edit; a second request; a cancelled run;
and the refusals. The curves' samples and the names' heights are tested in
[cameras/tests.rs](../../crates/sfm-explorer/src/colour_model_panel/cameras/tests.rs).
The histogram's
own tests, the end bins and the two marks among them, are in
[histogram/tests.rs](../../crates/sfm-explorer/src/histogram/tests.rs). The
dock's side is in
[dock/tests.rs](../../crates/sfm-explorer/src/dock/tests.rs), and `ui_basic`
raises the panel from the Scene tree's row in a real window, and clicks *List in
Track Table* there, which brings the Track Table to the front.
