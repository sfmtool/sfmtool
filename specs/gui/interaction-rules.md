# Interaction Rules

SfM Explorer, sfmtool's desktop viewer for reconstructions, shows the same
things in many panels: an image is a thumbnail in the Image Browser, a row in
the Scene tree, a frustum in the 3D view and a row in Track View, and a point
is a dot in the 3D view, a feature in Image Detail, a bench row and a Track
Table row. A person learns what a click does in one panel and expects it to do
the same kind of thing everywhere. This spec holds the rules every pointer
gesture in the viewer follows: a click, a double-click, a right-click, a hover,
a press on a mark, the modifier clicks of a list with a multi-selection, and a
picture still drawn while its replacement loads.

Each rule has a number, G1 to G13, so a spec, an audit finding or a commit can
cite it. A panel's spec says which rule each of its gestures follows ("Click:
G1. Double-click: G2, enter camera view") and states only what the rule leaves
to the panel, such as which panel a double-click raises. `specs/STANDARDS.md`
§ ["A viewer gesture follows the interaction
rules"](../STANDARDS.md#a-viewer-gesture-follows-the-interaction-rules) holds
every gesture to them, with no documented exceptions: where a gesture and a
rule disagree, the gesture changes, or the rules change for every panel at
once. The `audit-hygiene`, `audit-specs` and `gui-bug-bash` skills check the
code, the specs and the running viewer against them.

The viewer does not follow every rule in every panel. The gestures that
differ are the findings of
[`reports/2026-11-21-gui-interaction-audit.md`](../../reports/2026-11-21-gui-interaction-audit.md),
and the work that brings each into line is
[drafts/gui-interaction-rules.md](../drafts/gui-interaction-rules.md).

## The rules

**G1. A click selects what it is on, and nothing more.** The selection is the
viewer's one selected item of each kind: a reconstruction, an image, a camera,
a point, a stored annotation, a measurement or an edge, with one vertex of it or
of the focused annotation item, and the bench observation Track View edits. Other panels follow it:
the Image Browser and the Scene tree scroll it into view, the Track Table
scrolls its row into view, Track View does so with the selected image's row,
and Image Detail reveals a pixel it names under G5. A click never moves the 3D
view, never raises a panel and never pushes a version. A click on a mark or a
line drawn over the photograph in Image Detail leaves that photograph shown: a
vertex of an edge that is in another image and drawn where it projects is selected,
and its image is not. The sign of a vertex in another image, which shows that
image, is a control (G10). A click on the item
already selected keeps it selected: a click never toggles. A click on empty
space in the 3D view, or on a place in Image Detail where nothing a click
selects is drawn
(empty photograph, a keypoint the solve matched to no point, the panel around
the photograph), clears the selection a click there could have made: the image
and the point in the 3D view, the point in Image Detail. G1, like G2 and G3, applies to
what a panel shows as current; a picture a panel still draws while the one
selected loads takes the gestures G13 gives it.

**A Ctrl-click on the item already selected clears that selection**, for every
kind the viewer can leave with none selected; a reconstruction is not one of
them (below). A Ctrl-click on an item not selected selects it as a click does, since each kind
has one selected item. This is the single-selection form of G12's Ctrl-click,
which adds an item to a selection or takes it out, so a panel that gains a
multi-selection extends it rather than changing it; in a list that has a
multi-selection, a Ctrl-click is G12's. A Ctrl-click is a click with Ctrl held
and neither Shift nor Alt, and on macOS, Cmd stands for Ctrl, as in G12. It does
none of a double-click's actions and moves no view: a Ctrl double-click is two
Ctrl-clicks. A Ctrl-click on empty space names no item and changes nothing. A
Ctrl-click on a control (G10) or on an Edit History row (G11) does what a click
does. What a Ctrl-click on the selected item clears, by what the target denotes:

| The target denotes | A Ctrl-click on the selected one clears |
|---|---|
| A reconstruction (its Scene tree row, or its Colour Model row, whose click selects it) | Nothing. A reconstruction is selected whenever one is loaded, since it is what the panels show, so a Ctrl-click on one is a click: on the selected one it keeps the reconstruction and every selection inside it, and writes no row. |
| An image (a thumbnail, a minibar position, an image row, a frustum, a row of Track View's table in Viewed mode or its mark in the picture of the view-direction term, a row, a bin of an images' histogram or a tick under a residuals' histogram in the Colour Model panel, a per-image histogram bin or the image name in the extrinsics header in Camera Intrinsics) | The image. Its camera stays, as it does when the image is cleared any other way (`select_image(None)`). A frustum's click selects the image and its camera, and its Ctrl-click clears only the image. A histogram bin names the image its click would select. |
| A camera (a Camera Intrinsics row in the Scene tree, a camera's title in the Colour Model panel) | The camera, and the image taken through it with it (`select_camera(None)`). |
| A point (a dot in the 3D view, a feature in Image Detail, a Points row, a Track Table row, a bin of the Colour Model panel's histogram of the view-direction terms' sizes) | The point. A histogram bin names the point its click would select. A focused item stays focused. |
| A view of a point (a bin of the Colour Model panel's histograms of the residuals), whose click selects the point and the image | The point. The image stays. A histogram bin names the view its click would select. |
| A stored annotation (an Annotations row, its link in Annotation View with nothing selected, a measurement's or an edge's line in the 3D view or Image Detail) | The annotation, and its vertex. A focused bench item stays as it is, an annotation item and its vertex included. |
| A vertex of an annotation, stored or the focused item (a distance's endpoint block in Annotation View or its mark in the 3D view or Image Detail, an edge's vertex row in Annotation View or its mark in the 3D view or Image Detail, in the vertex's own image or projected into another, the tip of an arrow of the focused edge item in Image Detail) | The vertex alone: the image and the stored annotation its click selected stay selected, and a focused item stays focused. |
| An item on the bench (a Bench row) | The focus: the focused item is unfocused, as clearing *Edit* does (`AppState::unfocus_bench_item`). Its node stays selected. |

Both clicks of every target of a kind go through one `AppState::click_*`
method for that kind, three for a vertex (a stored annotation's, the
focused item's, and that of either where it is drawn projected, whose image the click
does not select), so the panels cannot differ on what a Ctrl-click clears (G8).

**G2. A double-click does what the target stands for, which a click does
first.** It is the click, then one action chosen by what the target denotes:

| The target denotes | The double-click |
|---|---|
| An image (a thumbnail, an image row, a frustum, a row or a tick under a residuals' histogram in the Colour Model panel, the image name in the extrinsics header in Camera Intrinsics) | Enter camera view through it. |
| A pixel of an image (a Track View observation row or its mark in the picture of the view-direction term, an Annotation View endpoint block or vertex row, an endpoint's mark in the 3D view or Image Detail, the mark of an edge's vertex in the 3D view or Image Detail, projected or not, the tip of an arrow of the focused edge item in Image Detail) | Enter camera view through its image, turned until the pixel is inside the middle 1/2 of the viewport (`Viewer3D::look_through_toward_feature`). |
| A point (a dot in the 3D view, a feature in Image Detail, a Points row, a Track Table row) | Put its track on the bench when it is not there already, which pushes a version, raise Track View on it, and move the 3D view onto it under G4. |
| An item on the bench (a Bench row) | Focus it, raise the panel that edits it on it (Track View for a track, Annotation View for an annotation), and move the 3D view onto a track's point under G4. |
| A stored distance (an Annotations row) | Put it on the bench when it is not there already, which pushes a version, raise Annotation View on it, and frame its endpoints in the 3D view. |
| A stored edge (an Annotations row) | Put it on the bench when it is not there already, which pushes a version, raise Annotation View on it, and frame its vertices that have a position in the 3D view. |
| A set of things (a reconstruction, a camera's images) | Frame the set in the 3D view. |
| A part of the reconstruction that one panel shows (the Colour Model row in the Scene tree) | Raise that panel, which follows the reconstruction the click selected. |
| A position inside a picture with nothing on it (empty photograph in Image Detail) | Zoom the picture about the pointer. |

A double-click raises a panel only through `AppState::show_panel_beside`, so
the raised panel never covers the one the gesture was made in (G9).

**G3. A right-click opens the target's menu and selects nothing.** The menu
acts on the target the right-click named, which the panel keeps while the menu
is open, so the selection stays as it was, no Action Log row is written and a
focused bench item stays focused. A point is one of many small things close
together, so while a point's menu is open, the panel it was opened in draws
that point with its hover highlight, the dot in the 3D view
(`Viewer3D::menu_point`), the feature in Image Detail
(`ImageDetailResponse::menu_point`) and the row in the Track Table, drawn with
the hover fill (`RowsView::menu_row`), and stops when the menu closes. The
menu's entries are the ones that fit
the target as it stands, and an entry that needs something the target lacks,
or that cannot run for another reason, is drawn greyed with hover text that
says why. Every menu is opened through `context_menu::on_secondary_click`, or
its `context_menu::on_secondary_click_where` form for a widget only part of
which carries the menu, or its `context_menu::once_decided` form for the 3D
view's, whose point or frustum is known only once the pick at the click's
pixel is read back, so a long left press never opens one and a right drag is
never a menu.

**G4. Moving the 3D view onto a point named outside the viewport.** A point
inside the middle 2/3 of the viewport on both axes is panned to; any other
point, including one behind the camera, first has the camera turn in place
until it is inside the middle 1/2, and is then panned to
(`Viewer3D::turn_and_move_target_to`). A point at infinity is turned toward
(`Viewer3D::turn_toward_bearing`). Nothing moves while a camera is held for
Move Camera, the framing of a set under G2 (`Viewer3D::zoom_to_fit_points`)
included, which says so in the status line. A double-click on a point in the
3D view itself pans only (`Viewer3D::move_target_to`), since that point is on
screen.

**G5. Image Detail reveals a pixel by panning, never zooming,** and only when
the pixel is outside the middle 90% of the view and the view is not at fit
(`Look::Reveal`).

**G6. The panel under the pointer owns the hover.** It sets the hover field it
produces and clears the other; leaving a panel clears both. Hover never
changes the selection, and every panel that draws the hovered thing
highlights it. A label the panel paints beside the pointer about what it
hovers, such as a measurement's hover text or Image Detail's hover tooltip,
stays inside the panel and never covers the pointer: it has a default side and
gap, and where it does not fit there it takes the next side that does, in the
order right, left, then below and above (the one the default leans towards
first), the same gap away, and slides along that side into the panel. Only a
panel too small for it on every side clamps it in place. egui's own tooltips
(`on_hover_text`) are placed by egui and are not such labels.

**G7. A mark or handle drawn over other content owns its press.** A click on
it selects or moves what the mark stands for, never what lies underneath.

**G8. One gesture is one code path.** The same gesture on the same kind of
target, in two panels, calls the same function, so the two cannot drift
apart. A menu offered in two places is one menu (the image menu, the point
menu).

**G9. A gesture that raises a panel never covers the panel it was made in.**

**G10. A control is not a selection target.** A switch, a pin, a button, a
field, a chip such as Track View's recent items, and a tool such as the eraser
do what their label or their hover text says on a single click, which may
push a version. A tool that is on, such as the eraser brush or *Add
vertices* in Image Detail, takes the unmodified left presses on the picture it works on,
also over a mark or a handle that owns its press otherwise (G7). G1 and G2 apply
to the things the panels show, not to these.

**G11. In a list of states, a click moves to the state.** A row of the Edit
History panel is a version of the document rather than a thing in it, so
selecting the row and moving the cursor to that version are one act: a click
moves the cursor, and nothing else in the viewer is selected by it.

**G12. A list with a multi-selection.** A click selects the row alone and makes
it the anchor. Ctrl-click adds the row to the selection, or takes it out, and
makes it the anchor. Shift-click selects the rows from the anchor to the row,
in the order the list shows, in place of the selection. Ctrl+Shift-click adds
those rows to the selection. On macOS, Cmd stands for Ctrl. Track View's
observation table in Edited mode is such a list; in Viewed mode it has no row
selection, and its rows are G1's image targets. A mark that stands for one of its rows, an
observation's mark in Image Detail's bench layer, its circle on the 3D view's
bench figure or its mark in Track View's picture of the view-direction term,
takes the row's click and Ctrl-click.

**G13. A picture kept while its replacement loads takes no click.** A panel
that keeps drawing the picture it showed before while the one now selected
loads, as Image Detail keeps the previous photograph until the new one's first
tiles land, takes no click, double-click, drag or right-click on that picture:
the drawn picture is not the selected one, so a click would select, edit or
open a menu on something the user did not choose. No selection is made or
cleared, no drag pans the view or moves a mark, and no menu opens. Hover still
works under G6, and the wheel and the keys that move the view, such as `Z`,
still move it, and the view they leave carries over to the picture that
replaces it. Once the selected picture is
drawn, G1 to G12 apply to it as usual.

In Image Detail, a press on a mark, an arrow's tip or a line of a measurement
or an edge, or on the indicator of a measurement off screen, lives only from
one frame to the next in which the panel draws the photograph the press was
made on, as the selected one. Any other frame abandons it for good: one that
keeps the photograph while another loads, draws another photograph or none, or
does not show the panel. What the press moved is drawn back, and its release
does nothing, also where the photograph is drawn again by then. The photograph
is known by its image's name as well as its index, so an image that takes its
index, after a delete or a sort, is another photograph.

## Where the rules live in the code

The functions the rules name are the ones every panel calls, which is how a
rule stays one code path (G8):

- [click.rs](../../crates/sfm-explorer/src/click.rs): `Click`, which of G1's
  two clicks a click was, read at the click with `Click::now`, and handed to
  the `AppState::click_*` method of the item's kind, which selects the item
  or, on a Ctrl-click of the selected one, clears it (G1); and `RowClick`,
  which of G12's four clicks a click on a row was, read with `RowClick::now`
  (G12).
- [context_menu.rs](../../crates/sfm-explorer/src/context_menu.rs):
  `on_secondary_click`, `on_secondary_click_where` and `once_decided`, which
  open a menu on a right-click and on nothing else (G3).
- [layout.rs](../../crates/sfm-explorer/src/layout.rs):
  `AppState::show_panel_beside`, the raise that never covers the panel a
  gesture was made in (G2, G9); [panel-layout.md](panel-layout.md) § "A raise
  from a gesture" describes it.
- [viewer_3d/mod.rs](../../crates/sfm-explorer/src/viewer_3d/mod.rs):
  `Viewer3D::move_target_to`, `Viewer3D::turn_and_move_target_to` and
  `Viewer3D::turn_toward_bearing`, the moves onto a point (G4), whose
  fractions are the constants `PAN_ONLY_FRACTION` (2/3) and
  `TURN_INTO_FRACTION` (1/2); and `Viewer3D::look_through_toward_feature`,
  camera view toward a pixel (G2). [viewport-navigation.md](viewport-navigation.md)
  § "The point context menu" describes the moves.
- [image_detail/view.rs](../../crates/sfm-explorer/src/image_detail/view.rs):
  `Look::Reveal`, Image Detail's reveal (G5), whose margin is the constant
  `REVEAL_MARGIN` (0.05 of the panel on each side) in
  [image_detail/mod.rs](../../crates/sfm-explorer/src/image_detail/mod.rs).
- [image_detail/mod.rs](../../crates/sfm-explorer/src/image_detail/mod.rs):
  `ImageDetail::what_to_show`, which keeps the previous photograph while the
  selected one loads, and the hover-only sense `ImageDetail::show` gives the
  panel meanwhile (G13).
- [image_detail/measurements.rs](../../crates/sfm-explorer/src/image_detail/measurements.rs):
  `ImageDetail::carry_measurement_press`, which abandons a press on a
  measurement or an edge unless the frame before drew the same photograph (G13).
- [state.rs](../../crates/sfm-explorer/src/state.rs): `AppState::own_hover`,
  through which the panel that has the pointer sets the hover it produces and
  clears the other, and `AppState::forget_unowned_hover`, which clears both
  after a frame in which no panel owned the hover (G6);
  [cross-panel-hover.md](cross-panel-hover.md) describes them.
- [pointer_label.rs](../../crates/sfm-explorer/src/pointer_label.rs):
  `place_beside_pointer`, where a label painted beside the pointer goes (G6),
  called by `measurement_marks::draw_hover_text` and Image Detail's
  `overlay::draw_tooltip`.
- [image_menu.rs](../../crates/sfm-explorer/src/image_menu.rs): `image_menu::show`,
  the one image menu (G8), which a Scene tree image row, an Image Browser
  thumbnail, a frustum in the 3D view and a Colour Model panel row open; [scene-graph.md](scene-graph.md)
  § "Tree rows" describes it.
- [point_menu.rs](../../crates/sfm-explorer/src/point_menu.rs):
  `point_menu::show`, the one point menu (G8), which a point in the 3D view
  and a Track Table row open, the row's without the entries that act at the
  pixel right-clicked, which do not fit a row (G3);
  [viewport-navigation.md](viewport-navigation.md) § "The point context menu"
  describes it.
