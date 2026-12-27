# The Colour Model Panel

A photograph's colours depend on its exposure, its white balance and its lens as
well as on the scene. A reconstruction's colour model holds, for each image, how
much brighter it is than the others and in which channels, so that the colours
of different photographs can be compared. The Colour Model panel of SfM Explorer
shows those numbers as a table and as histograms, so that a person can see
which images are far from the rest and how well each image's numbers are known.

## What the panel follows

The panel is `Tab::ColourModel`, titled **Colour Model**, wire name
`colour_model`. It is
[colour_model_panel.rs](../../crates/sfm-explorer/src/colour_model_panel.rs)
(`ColourModelPanel`: the drawing, and what the pointer did, which the dock
applies in `TabContext::apply_colour_model_response`), with its numbers in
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

It shows the images' records only. It does not show the cameras' vignetting and
response curves, the points' view-direction terms, or how far each view is from
what the model predicts; sections for those are proposed in
[drafts/colour-model-view.md](../drafts/colour-model-view.md), and nothing in
the panel stands in for them.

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

A section that can be collapsed and starts open. It has the histograms, then the
table.

### The table

One row per image. The headings stay at the top of the panel while the rows
scroll under them, and only the rows on screen are laid out.

In a panel narrower than the table, only the table scrolls sideways: the
header, the *Connected set* dropdown and the histograms stay where they are, and
the sideways scroll bar is at the bottom of the panel. *Img* and *Name* are
pinned at the panel's left edge, as the Track Table's Point column is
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
- **A heading and the dropdown** are controls (G10).

A selection made in another panel scrolls to its row once, where the row is not
already on screen. A click in this panel never scrolls it: a click on a bin
would otherwise move the bin away from the pointer that is stepping through it.

## On the wire

`get_colour_model` reports the header's figures, the cameras' curves and the
histograms, `edges` and `counts` as the panel bins them, for every connected
set; `get_colour_records` lists the table's rows
([mcp-server.md](mcp-server.md#get_colour_model--get_colour_records)). Each row,
heading and bin is a widget with a name, `Image #3 images/IMG_0003.jpg`, `Sort
by Exposure`, `exposure offset 0.2 to 0.4 stops: 3 images`, so `get_widgets`
lists it and `click` presses it.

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
hovered image, marked, and no others; and a new version's figures. The histogram's
own tests, the end bins and the two marks among them, are in
[histogram/tests.rs](../../crates/sfm-explorer/src/histogram/tests.rs). The
dock's side is in
[dock/tests.rs](../../crates/sfm-explorer/src/dock/tests.rs), and `ui_basic`
raises the panel from the Scene tree's row in a real window.
