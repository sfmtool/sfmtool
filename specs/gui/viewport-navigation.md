# Viewport Navigation

Viewport navigation is how the user moves the camera of SfM Explorer's 3D
viewport to look at a reconstruction from any position. The camera orbits a
target point in front of it: mouse drags orbit around the target, pan, and zoom
toward it; W/A/S/D/R/F fly the camera and Q/E roll the horizon; holding Alt
makes the same inputs move the target instead of the camera; and Z frames all
visible points. This spec covers the camera model, the mouse, trackpad and
keyboard bindings, Maintain Z-up and zoom to fit. How Windows precision
touchpad gestures reach the viewer is in
[windows-precision-touchpad.md](windows-precision-touchpad.md).

For the visual rendering of the target indicator and supernova effect, see
[point-cloud-rendering.md](point-cloud-rendering.md#target-indicator).
For the overall user experience goals, see
[user-experience.md](user-experience.md).

## Coordinate System

- **Z-up**: The world coordinate system uses Z as the up direction
- **Right-handed**: The coordinate system is right-handed.
- **Origin**: The world origin (0, 0, 0) is the primary reference point
- **Ground plane**: The XY plane at Z=0 serves as the ground plane grid

## Navigation Model

The viewport uses an **orbit camera** model with these properties:

| Property | Description |
|----------|-------------|
| `position` | Camera location in world space |
| `orientation` | Quaternion rotation from world to camera coordinates |
| `target_distance` | Distance from camera to the target/pivot point |
| `world_up` | The world up direction, default (0, 0, 1). Modified by tilt/roll controls (see [Dolly / Fly Navigation](#dolly--fly-navigation)) and by looking through a camera, and turned back to (0, 0, 1) by [Maintain Z-up](#maintain-z-up). |
| `fov` | Vertical field of view in radians, adjustable via FOV zoom (see [FOV and aspect ratio](#fov-and-aspect-ratio)) |

### Target Point

The **target point** is the point `target_distance` units in front of the camera
(along the forward direction). This point serves as:
- The orbit pivot during rotation
- The focus point for zooming
- The point the camera is always looking at

The target point moves with the camera during panning, and is recalculated
during Zoom to Fit to center on the point cloud.

## Controls

### Mouse Controls

| Action | Input | Behavior |
|--------|-------|----------|
| Orbit | Left button drag | Rotate camera around the pivot point |
| Pan | Middle button drag | Translate camera and target parallel to view plane |
| Pan | Shift + Left button drag | Translate camera and target parallel to view plane |
| Zoom | Right button drag | Move camera toward/away from target |
| Zoom | Scroll wheel | Move camera toward/away from target |
| Nodal pan | Alt + Left button drag | Pivot camera in place; target orbits around camera (see [Target Control](#target-control-alt-mode)) |
| Target push/pull | Alt + Scroll | Move target forward/backward along view direction |
| Pan | Alt + Shift + Left button drag | Pan camera and target (same as Shift+drag, target visible) |
| Set target | Alt + Click | Set target to the point under the cursor (depth pick); selects nothing (see [Depth-Under-Cursor Auto-Targeting](#depth-under-cursor-auto-targeting)) |
| Enter camera view | Double-click frustum | Select frustum and enter camera view mode (see [camera-views.md](camera-views.md)) |
| Point menu | Right button click on a point | Open that point's context menu (see [The point context menu](#the-point-context-menu)) |
| Image menu | Right button click on a frustum | Open the image menu on that frustum's image (see [The image menu on a frustum](#the-image-menu-on-a-frustum)) |
| Edit on Bench | Double-click a point | Select that point, put its track on the bench, raise Track View, and pan so the target lands on the point, or turn toward a point at infinity (see [The point context menu](#the-point-context-menu)) |

The clicks in this table follow the interaction rules
([interaction-rules.md](interaction-rules.md)). Click a frustum or a point:
G1. Double-click a frustum: G2, enter camera view. Right-click a point: G3,
the point menu below. Right-click a frustum: G3 and G8, the image menu, below.
Double-click a point: G2, with the move G4 gives a point on screen.

Every binding above belongs to the viewport's **Navigate** tool, which is on at
launch. The tool strip at the viewport's left edge chooses between it and the
**eraser brush** ([edits/eraser-brush.md](edits/eraser-brush.md)), which takes
the unmodified left drag to paint points and delete them on release. With the
brush on, Alt + left drag orbits in free view as well as in camera view, in
place of the nodal pan, a click selects nothing, and bench handles take no
press; every other binding above is unchanged.

### The point context menu

A right **click** on a point -- press and release inside egui's drag threshold
-- opens a small menu on it. A right **drag** is the zoom
above, and the threshold is what tells the two apart: the zoom reads which
buttons are down (`platform::middle_and_secondary_down`), which says nothing
about press and release, so the menu
hangs off egui's own `clicked_by(Secondary)` instead. The zoom, like every drag
of the viewport, starts only once egui has ruled the click out
(`Viewer3D::handle_drag`), so a right click that moves a little opens the menu
and leaves the camera where it was. The drag's first move takes in the motion
made under the threshold, so the drag moves the camera as far as the pointer
moved. The Image Detail overlay's
menu is opened the same way and for the same reason
([multi-panel-image-browser.md](multi-panel-image-browser.md)).

The point is the one the GPU pick reports at the **click's own pixel**, as a
left click's is. The pick reaches the CPU through the readback a frame or more
after the click, so the click waits for it (`Viewer3D::menu_pick`): the
viewport records the click's pixel and place, the next 5×5 read is copied at
that pixel wherever the pointer has gone (`Viewer3D::readback_pixel`),
`App::process_pick_readback` hands the read back (`Viewer3D::pick_read`), and
the menu opens at the click's place on the frame after the read arrives.
Under G3, while it is open the viewport draws its
point with the hover highlight in place of the hovered point
(`Viewer3D::hover_highlight`), unless the point is the selected one, and stops
when the menu closes on a choice, a click or Escape. The hover pick the viewport is handed each frame is
not used: it was read where the pointer was on an earlier frame, so a
right-click made straight after a move would name whatever was under the old
place. The pick encodes a point's **dot and its patch to the same id**, so
right-clicking a surfel names the point it belongs to, exactly as
left-clicking it selects that point. A right click on a frustum opens the image
menu instead ([The image menu on a frustum](#the-image-menu-on-a-frustum)). A
right click on empty space opens nothing, and closes a menu that was up. With
the eraser brush on, the viewport hovers no point and a right-click names none.

Two entries, in this order:

| Entry | What it does |
|-------|--------------|
| `Edit on Bench` | Puts the point's track on the bench as a track-stage track and raises Track View on it ([track-view.md](track-view.md)) |
| `Retriangulate Point ▸` | A submenu of `All Observations` and `Consensus`: re-solves the point from its own observations, every one or those a majority of its track agree on, at these poses and these lenses, as one version; `Consensus` keeps every observation and selects one that disagrees ([edits/retriangulate-point.md](edits/retriangulate-point.md)) |

After a separator comes `New Measurement from Here`, offered whether or not
an item is focused: a new measurement item on the point's node's bench with
endpoint A at the pixel that shows the **spot right-clicked**, focused, with
Annotation View raised beside the 3D view, never over it (G9), in one version
(`Put distance from IMG_0042@142,198 on the bench`). On the frame the
right-click lands, the viewport keeps its pick ray, through the click's place
with that frame's camera. When the pick names the point, the menu meets that
ray, taken back through the node's display transform, with the plane of the
point's patch frame, and records the texel `(s, t)` of the drawn surfel under
the click with the point (`MenuTarget::Point`, an `annotations::distance::PointSpot`),
since the pointer may have moved by then and the entries are chosen on later
frames still. An entry maps that texel
into the image of the point's reference observation, the one its bitmap is
rendered from, through that observation's square, so the endpoint resolves
back to the point at that texel unless another square there wins. Where there
is no texel -- the point is drawn as a dot, the click landed on its dot outside
the square, the ray sees the square's back or meets its plane at under 5°, or
the texel's place is outside the reference image or on a square facing away
from its camera -- the entry takes the point's **reference pixel**, the image
and keypoint of its reference observation, texel `(0, 0)`
([annotation-view.md](annotation-view.md) § "The spot under the pointer").
It is greyed with the reason as hover text while a background task holds the
node, on a view-only bench, and where the point has no reference pixel (`MeasurementStart::at_point`, which the dock
hands the viewport each frame as `Viewer3D::measurement_start`), and reports
`PointGesture::NewMeasurementHere`, which `AppState::start_measurement_at_point`
carries out after the point is selected
([annotation-view.md](annotation-view.md) § "Creating a measurement").

With a measurement item focused, two more follow it:
`Set Endpoint A Here` and `Set Endpoint B Here`, which set that endpoint of the
focused item to the same pixel, the one that shows the spot right-clicked or
the reference pixel, as one bench step
([annotation-view.md](annotation-view.md) § "Setting an endpoint by hand"
and § "The spot under the pointer"). Opening the menu leaves the item focused
(G3), so the menu keeps the two entries while it stands open. They are greyed
with the reason as hover text while a step on the item would be refused, on a
node other than the item's, and where the point has no reference pixel: no
patch frame, no reference observation, or a point at infinity
(`EndpointTarget::at_point`). The dock hands the viewport the focused
item each frame (`Viewer3D::endpoint_target`), and the entry reports
`PointGesture::SetEndpointHere`, which `AppState::set_endpoint_at_point`
carries out after the point is selected.

After another separator comes `Save Patch...`, last: it writes the point as a
patch file, from the version shown, through the save dialog
([saving.md](saving.md) § "Save Patch"). It is greyed with the reason as hover
text where the point has no patch to save: the reconstruction holds no patch
frames or no inline keypoints, or the point's patch frame is zero
(`save_patch::save_patch_refusal`). A running operation does not grey it, since
saving changes nothing. It reports `PointGesture::SavePatch`, which selects the
point and leaves the dialog to `app.rs`; Image Detail's menu offers the same
entry and reports the same request.

`Edit on Bench` is what ticking Track View's *Edit* box over the selected
point does, reached from the viewport: `AppState::put_point_on_bench`, which
focuses the item already there when one came from that point. It raises that
panel afterwards because this gesture is made somewhere the panel is not,
unless Track View is a tab behind the 3D viewer in its own node, where a raise
would hide the viewport ([panel-layout.md](panel-layout.md) § "A raise from a
gesture"). Both entries are drawn and greyed
while an operation is running on the node, carrying the state's own busy
sentence, and `Retriangulate Point` is also greyed where the node cannot be
retriangulated, with the sentence of `state::edits::retriangulate_refusal`; a
greyed `Retriangulate Point` is a plain item, not a submenu.

The menu **reports** rather than acts: the viewport holds the selected node
borrowed out of `AppState` while it draws, so what it leaves behind is a request
the frame carries out afterwards. Selecting the point is part of choosing, not
part of opening (G3): `AppState::apply_point_gesture` selects the point before
it carries out the entry, and a menu dismissed without a choice leaves the
selection as it was.

The same menu opens on a right-click of a Track Table row
([track-table.md](track-table.md) § "Selection and hover"), without *New
Measurement from Here*, *Set Endpoint A Here* and *Set Endpoint B Here*: they
act at the pixel the right-click landed on, and a row has no pixel, so they do
not fit its target (G3). Both places lay the entries out through `point_menu::show`
([point_menu.rs](../../crates/sfm-explorer/src/point_menu.rs)), so the entries
they share, their order and their greyed states are the same (G8); the 3D view
passes the spot under the click with `at_pixel: true`, and a row the point's
centre with `at_pixel: false`.

**A double-click on a point is `Edit on Bench` without the menu** -- the dot or
its patch, since the pick gives the two one id. It is the same request the entry
reports, so the two gestures are one code path, and it is resolved where the
click is: the pick arrives a frame late through the GPU readback, so the flag
saying the click was a double travels with the pending click and the two meet in
`process_pick_readback`. That phase runs after the egui pass has put the dock
back in the state, which is what makes the raise land on the real dock rather
than on the placeholder a tab body sees.

A double-click arrives as two clicks and the first of them has already selected
the point, so the selection moves once and the Action Log carries one
`Selected point …` row however many clicks named it. Staging a point a track
already came from focuses that track rather than putting a second one on
([bench.md](bench.md)), so a repeated double-click raises the panel on the item
that is already there. A double-click on a frustum or on empty space keeps its
own meaning: camera view, and clearing the selection.

The double-click also moves the viewport, which the menu entry does not: it
pans so the orbit target lands on the point, by the smallest camera motion that
does it (`Viewer3D::move_target_to`). The orientation is kept, the camera moves
by the component of its offset to the point that is perpendicular to the view
direction, and the orbit distance becomes the point's depth. The point moves to
the centre of the viewport at the size it was drawn, over the same ~200ms eased
transition and target flash as Alt + Click. Being a pan, it leaves camera view.
It moves nothing when a camera is in hand (the motion would move the held
camera, which the double-click does not ask for) or for a point behind the
camera. With Alt held the double-click is two Alt + Clicks, which set the
target and do none of this.
A double-click on a track's Bench row in the Scene tree moves the viewport onto
the track's own point under G4 ([scene-graph.md](scene-graph.md) § "Tree
rows").

**A double-click on a point at infinity turns the camera toward its bearing**
(`Viewer3D::turn_toward_bearing`, G4). Its stored coordinates are a direction
rather than a place, so there is no target to put on it and no pan that changes where
it is drawn. The camera turns in place, level with the world's up, by about as
little as brings the bearing inside the middle 1/2 of the viewport on both axes,
over the same ~200ms transition; the position and the orbit distance stay, and
there is no target flash, since the target has not landed on anything. A bearing
already inside the middle 1/2 is left where it is, and one behind the camera is
looked along. A turn in place is a free look, so camera view is kept, as nodal
pan keeps it. The bearing is the stored direction put through the node's
rotation alone, as the renderer draws it at `w = 0`. Image Detail's double-click
on a feature whose point is at infinity does the same
([multi-panel-image-browser.md](multi-panel-image-browser.md)). Nothing turns
while a camera is in hand.

### The image menu on a frustum

A right **click** on a camera frustum opens the **image menu** on that
frustum's image, the menu a Scene tree image row and an Image Browser thumbnail
open ([scene-graph.md](scene-graph.md) § "Tree rows", which owns its entries).
Every place that has it shows one menu (G8): the viewport lays it out with the same
`image_menu::show` in
[image_menu.rs](../../crates/sfm-explorer/src/image_menu.rs), and the dock
carries the chosen entry out through the same `apply_image_menu_action`. The
frustum is any loaded node's, not only the selected node's, and the menu's
greyed states are that node's.

The click is decided as the point menu's is: the frustum is the one the GPU
pick reports at the click's own pixel, read back a frame or more later, and
the menu opens at the click's place once it arrives
(`context_menu::once_decided`). The image is latched (`MenuTarget::Image`),
since the pointer may have moved by the time an entry is chosen; the dock hands the
viewport the image menu of the latched node each frame
(`Viewer3D::image_menu_node`). Since a frustum names its
image without doubt, no point is drawn as the menu's target (G3).
The menu closes when its node is closed
or its image no longer exists, and clicking a greyed entry to read why leaves
it up, as it does in the other three places.

### Measurements in the view

The selected measurement, the focused measurement item and, with the HUD's
*Show all measurements* on, every stored measurement of every visible
reconstruction are drawn in the scene: a mark at each endpoint that resolves
to a finite position, through the node's display transform, and a line between
two such. A piece in front of the scene is drawn at full strength and a piece
behind it at `BEHIND_OPACITY`, with no fade with distance, as the hidden part
of a highlighted surfel's outline is. The hit test reads the projection alone,
so a measurement behind the scene is hovered and clicked as one in front of it
is. A press on a mark or a line is theirs (G7), taken before navigation
reads the pointer, so it neither orbits nor picks: a click on a mark selects
the measurement and that endpoint, a double-click enters camera view through
the endpoint's image turned toward its pixel, a click on a stored
measurement's line selects it, and hovering either shows the measurement's row
text. The bench figure's handles and the eraser brush take a press before the
measurements do. When no part of the selected measurement is in view, an arrow
at the view's edge points toward the projection of its midpoint, reflected
through the centre for a point behind the eye, labelled `Distance #2`; a click
on it frames the measurement without turning
(`Viewer3D::frame_keeping_orientation`). See
[annotation-view.md](annotation-view.md) § "Drawing measurements"; the code
is [viewer_3d/measurements.rs](../../crates/sfm-explorer/src/viewer_3d/measurements.rs).

The selected edge, the focused edge item and, with *Show all edges* on, every
stored edge are drawn in the scene in the same way, a mark at each vertex that
has a finite position, and a press on them, the hover text and the arrow at the
view's edge are the measurements'
([annotation-view.md](annotation-view.md#edges-in-the-3d-view)).

### Trackpad Controls

| Action | Input | Behavior |
|--------|-------|----------|
| Orbit | Two-finger drag | Rotate camera around the pivot point |
| Pan | Shift + two-finger drag | Translate camera and target parallel to view plane |
| Zoom | Ctrl/Cmd + two-finger drag | Move camera toward/away from target |
| Zoom | Two-finger pinch | Move camera toward/away from target |
| Nodal pan | Alt + two-finger drag | Pivot camera in place; target orbits around camera |
| Target push/pull | Alt + pinch / Alt + Ctrl + two-finger drag | Move target forward/backward along view direction |
| Pan | Alt + Shift + two-finger drag | Pan camera and target (same as Shift+drag, target visible) |

#### Camera View Mode Override

When in camera view mode, the default (unmodified) drag/scroll/gesture performs
**nodal pan** (free-look) instead of orbit, and Alt+drag performs **orbit**
instead of nodal pan. Additionally, all zoom controls (scroll wheel, Ctrl+drag,
right-drag, pinch) adjust the **FOV** instead of dollying the camera. This makes
free-look and FOV zoom the primary gestures in camera view, while orbit
deliberately exits it. See
[camera-views.md](camera-views.md#which-navigation-keeps-camera-view) for
details.

### Keyboard Shortcuts

| Key | Action | Behavior |
|-----|--------|----------|
| Z | Zoom to Fit | Frame all visible points (or view through selected camera if one is selected) |
| Home | Level Horizon | Reset `world_up` to Z-up without moving the camera |
| Shift+Home | Reset View | Reset to default camera position looking at origin with Z-up |
| Alt (hold) | Target Reveal | Show target indicator and supernova lighting effect; the HUD's **Target indicator** checkbox keeps them shown without Alt |
| WASD | Fly Movement | W=forward, S=back, A=left, D=right (camera-relative) |
| R / F | Fly Up / Down | Camera-relative up/down movement |
| Q / E | Tilt / Roll | Rotate horizon left/right around view axis, and turn [Maintain Z-up](#maintain-z-up) off |
| , | Previous Camera | In camera view mode: switch to previous camera image index |
| . | Next Camera | In camera view mode: switch to next camera image index |
| M | Move Camera | In camera view mode: take that camera in hand, so every navigation input moves it; again to commit |
| Enter | Commit Camera Move | While a camera is in hand: keep the pose as a version of the reconstruction |
| Esc | Cancel Camera Move | While a camera is in hand: put the viewport back on the stored pose, and push nothing |

`M`, `Enter` and `Esc` are the [Move Camera](edits/move-camera.md) edit's; the
last two do nothing when no camera is in hand. While one is, `Home`,
`Shift+Home`, the framing `Z` does with no camera selected and the `Z` that
would look through the held image again are refused with a status line; `Z`
with another image selected commits the move and then looks through that
image; and nothing else in the table above leaves camera view: the
viewport *is* the camera, so what would have moved the view moves the pose.

## Default Behavior

### Initial Camera Position

When no data is loaded or after Shift+Home reset:
- Position: (0, -5, 2) - behind and above the origin, looking forward
- Target: (0, 0, 0) - the origin
- Target distance: √29 ≈ 5.39, the distance from that position to the origin

### Auto-Framing on Load

When a reconstruction is first loaded:
- Camera moves to frame all points (using the same zoom-to-fit logic)
- The center of the outlier-trimmed bounding box becomes the new target point
- Camera distance is calculated to fit that bounding box in view
- Camera orientation is preserved (default initial orientation on first load)
- A reconstruction with only points at infinity is turned toward them instead
  (see [Points at Infinity](#points-at-infinity))

## Orbit Behavior

Orbiting uses spherical coordinates around the **target point** (the point
`target_distance` in front of the camera).

### Drag Direction Convention

The orbit follows a "camera moves with drag" convention:
- **Drag right**: Camera orbits clockwise (to the right) around the Z axis
- **Drag left**: Camera orbits counter-clockwise (to the left) around the Z axis
- **Drag up**: Camera moves up (decreases polar angle from Z axis)
- **Drag down**: Camera moves down (increases polar angle from Z axis)

This feels like grabbing the camera and moving it around the scene.

### Spherical Coordinates

1. **Horizontal orbit**: Changes the azimuthal angle (phi) around Z axis
   - `phi = phi - delta_x * sensitivity` (negated for correct direction)
2. **Vertical orbit**: Changes the polar angle (theta) from Z axis
   - `theta = theta - delta_y * sensitivity`

### Constraints

- Theta is clamped to (0.01, PI - 0.01) to prevent gimbal lock at poles
- The camera always maintains `world_up` orientation (no roll). `world_up`
  defaults to Z-up but can be tilted via fly mode controls. While
  [Maintain Z-up](#maintain-z-up) is on it is turned back to Z-up.
- The target distance is preserved during orbiting

### Sensitivity

- Orbit sensitivity: 0.01 radians per pixel of drag
- The sensitivity is a constant, with no setting for it (see
  [Non-goals](#non-goals))

## Pan Behavior

Panning translates the camera parallel to the view plane.

### Drag Direction Convention

Pan follows a "grab and drag the scene" convention:
- **Drag right**: Scene moves right (camera moves left)
- **Drag left**: Scene moves left (camera moves right)
- **Drag up**: Scene moves up (camera moves down)
- **Drag down**: Scene moves down (camera moves up)

This feels like grabbing the scene and dragging it around.

### Speed and the Target

Pan moves the camera along the view plane's right and up axes. The orbit target
is the point `target_distance` in front of the camera, so it moves with the
camera: the view direction and the target distance do not change, and the next
orbit turns about the new target. The speed is chosen so that a point at the
target distance stays under the cursor: one pixel of drag moves the camera
`2 · target_distance · tan(vfov/2) / viewport_height`, the world height one
pixel covers at that depth.

## Zoom Behavior

Zooming moves the camera toward or away from the target point:

1. Calculate new target distance by scaling current distance
2. Move camera to maintain the same target point in space
3. Minimum distance is clamped to 0.1 to prevent going through the target

### Zoom Sensitivity

- Scroll delta is multiplied by 0.1 to get a smooth zoom factor
- Zoom follows exponential scaling (multiply/divide by factor)

### FOV Zoom

A separate zoom operation that adjusts the camera's field of view instead of
moving the camera. This is distinct from the standard dolly zoom (which
changes `target_distance`) — FOV zoom changes `fov` while the camera stays
in place.

FOV zoom is a gesture only in camera view mode. When viewing through a camera
(see [camera-views.md](camera-views.md#viewing-through-a-camera)), the camera
position is locked, so all zoom controls (scroll wheel, Ctrl+drag, right-drag,
pinch) adjust the FOV instead of dollying (see
[Camera View Mode Override](#camera-view-mode-override);
`viewer_3d/input.rs`). The FOV starts from the best fit to the camera's
intrinsics and the gesture adjusts it from there.

In free navigation the FOV is set from the viewport HUD's Camera section
(10°–120°, [viewport-hud.md](viewport-hud.md)), and no gesture changes it (see
[Non-goals](#non-goals)). A gesture would need a binding distinct from the dolly
zoom (scroll wheel / Ctrl+two-finger drag), which is the binding camera view
mode repurposes. Other 3D applications also treat FOV as a camera property
rather than a viewport gesture:
- **Blender**: No default shortcut for viewport FOV. The viewport focal
  length is only adjustable via the N-panel sidebar (View tab → Focal
  Length). Blender uses Shift+Ctrl+MMB drag for dolly (moving the camera
  through the target point), which is distinct from scroll-wheel zoom.
- **Cinema 4D**: Uses the **2 key** + Ctrl+drag for dolly zoom. FOV is
  controlled through camera properties, not a viewport gesture.
- **Maya**: The `\` key toggles a mode where zoom/track don't adjust camera
  parameters — but FOV itself is a camera property, not a viewport control.
- **Houdini**: Alt+RMB drag for zoom. No dedicated FOV gesture; focal
  length is a camera parameter.

## Dolly / Fly Navigation

WASD keys for first-person movement through the scene, like a video game fly
camera. The keys sit right next to the Shift/Ctrl/Alt modifiers that are
already used for navigation, so they're easy to reach without changing hand
position.

| Key | Action |
|-----|--------|
| W | Move forward (along view direction) |
| S | Move backward |
| A | Strafe left |
| D | Strafe right |
| R | Move up (camera-relative up) |
| F | Move down (camera-relative down) |
| Q | Tilt (roll) left |
| E | Tilt (roll) right |
| Home | Level horizon (reset `world_up` to Z-up) |

The target point moves with the camera during fly movement (same as pan), so
that releasing WASD and orbiting still feels natural — you orbit around
whatever is in front of you at the current target distance.

Speed scales with target distance — moving fast when far from things, slow
when close. Shift acts as a sprint multiplier (3×) for quick repositioning.

With Ctrl/Cmd down a letter belongs to a shortcut instead (Ctrl+S saves, Ctrl+D
duplicates the focused bench item), and no fly key moves the camera, so saving
does not also fly backward. Shift and Alt are not reserved: Shift is the sprint,
and Alt shows the target, which is useful while flying.

Any fly key press also exits camera view mode, so you can start flying
immediately from a camera view.

While any WASD/R/F/Q/E key is held, mouse drag and two-finger drag switch to
nodal pan (same as Alt+drag — camera stays fixed, view direction changes,
target slides to new look-at point). This matches video game conventions where
mouse-look rotates your view while moving. Fly mode does not affect the target
indicator or supernova visibility — if the target is visible (via Alt hold or
the HUD's **Target indicator** checkbox), it stays visible while flying.

The navigation mode is locked when a fly-key-initiated drag starts and held
until the drag ends. If you release the fly keys while still dragging, the
drag completes as nodal pan — it does not switch to orbit mid-gesture. The
next drag after that returns to normal orbit. This does not apply to Alt —
pressing and releasing Alt mid-drag switches between orbit and nodal pan
immediately, which is core to the fluid exploration workflow described in
[Target Control](#target-control-alt-mode).

This complements orbit navigation well: orbit to examine something from
different angles, then fly to reposition to a completely different part
of the scene.

The fly keys move along the camera's own axes (`ViewportCamera::fly_move`).
The MCP `set_view` tool's `move` moves along the level axes instead
(`ViewportCamera::move_level`): forward is the view direction laid flat on the
XY plane, right is level (the right `D` strafes along while `world_up` is +Z),
and up is +Z, so an
instruction such as "move forward 2 m and rise 1 m" means the same thing
whichever way the camera is pitched. Its `turn` and `orbit` are the nodal pan
and the orbit by angles rather than by pixels (`nodal_pan_by`, `orbit_by`, the
methods the drags go through). See
[mcp-server.md](mcp-server.md#the-relative-forms).

### Tilt / Roll

Q and E rotate the camera's `world_up` direction around the view axis. This
tilts the horizon — orbit and pan will then operate relative to the new up
direction. The target indicator (visible when holding Alt) shows the current
up orientation, so you can see how tilted you are.

Home levels the horizon by resetting `world_up` to (0, 0, 1) without moving
the camera. Shift+Home does a full view reset (position, orientation, and
`world_up`).

Q and E turn [Maintain Z-up](#maintain-z-up) off, since rolling the view by
hand asks for a view that is not level. The Action Log records
`Maintain Z-up off`.

Tilt and roll have no mouse-drag binding (see [Non-goals](#non-goals)).
The candidates considered are Ctrl+drag (or Ctrl+left-drag), since Ctrl is
already the zoom modifier for trackpad and tilt is a less common operation,
and middle-click drag without Shift. Which one feels right is not decided.

### Maintain Z-up

**Maintain Z-up** is a checkbox in the HUD's Camera section
([viewport-hud.md](viewport-hud.md)), on at launch and not persisted. While it
is on and the viewport is not looking through a camera, the view turns itself
back to Z-up: `world_up` turns toward (0, 0, 1) and the view rolls to stay level
with it. The view direction, the camera position and the orbit target do not
move, so the result is what Home does, eased over up to a second.

Looking through a camera sets `world_up` to that camera's up, and nothing turns
it back while camera view lasts, including a free look inside it. Leaving
camera view, by any input that leaves it, starts the turn. So does ticking the
checkbox on a rolled view. Q and E, and an MCP `set_view` whose `up` or
`world_up` is not +Z, turn the setting off.

The turn is decided one frame at a time
([`righting::step`](../../crates/sfm-explorer/src/viewer_3d/righting.rs)). The
only state carried between frames is the turning speed. Each frame reads the
angle left between `world_up` and +Z and the last frame's speed, and sets the
new speed to the smallest of three values:

- the last speed plus `ACCELERATION · dt`,
- `MAX_SPEED`,
- the speed that, slowing down at `ACCELERATION`, stops after exactly the angle
  left.

That rule is a one-dimensional controller of its own,
[`motion::step`](../../crates/sfm-explorer/src/motion.rs):

    step(value, velocity, goal, dt, max_speed, acceleration) -> (value, velocity)

It accelerates toward the goal at `acceleration`, caps the speed at
`max_speed`, slows so that the value stops exactly at the goal, and, since the
velocity carries a sign, a velocity that points away from the goal first slows
through zero at `acceleration` before turning, so a goal that flips while the
value moves turns it round without a jump. `dt` is clamped to 0.05 s, so a
stalled frame moves the value no further than a normal frame would. Maintain
Z-up calls it with the angle to +Z as the value, the last speed as a velocity
toward 0, a goal of 0 and the two constants below; its pause rule stays its
own. The camera model proposal's preview drives its blend with the same
function ([edits/switch-camera-model.md](edits/switch-camera-model.md) § "The
motion").

`world_up` then turns by `speed · dt` along the great circle to +Z. The speed
profile is a trapezoid with continuous speed, so the view starts and stops
turning without a jump. There is no planned trajectory, so a view that some
other input moved between two frames is taken as it is found. A turn is
paused, with its speed reset to zero, while the setting is off, while looking
through a camera, and while an animated transition runs (a transition sets
`world_up` itself on every frame). It starts again from rest.

`MAX_SPEED` is 4 rad/s and `ACCELERATION` is 20 rad/s². With these, 180° takes
about 1 s and 90° about 0.6 s. A time exactly proportional to the angle would
need the speed to jump straight to its maximum and drop straight from it. These
constants give 0.2 s ramps at each end, which is the easing.

Two cases need a choice of how to turn:

- **Upside down.** When `world_up` points almost straight down, the great
  circle to +Z is undefined. The turn is then taken about the view direction,
  so the view rolls over rather than pitching.
- **Looking straight along the new up.** Here there is no roll to level to, so
  the orientation is left as it is while `world_up` still turns.

## Zoom to Fit Behavior

The Zoom to Fit operation (Z key) adjusts the camera to show all content while
**preserving the current viewing angle**. This feels like a "zoom to fit" that
keeps your orientation, rather than snapping to a fixed viewpoint.

### Algorithm

Zoom to Fit reads every visible point on the camera's right, up and forward
axes and takes, on each axis separately, the range from the 20th to the 80th
percentile (`sfmtool_core::numeric::quantile_in_place`), which leaves outliers
out of the fit. A point with a coordinate that is not finite has no place to
frame and is left out. The camera distance is the
larger of the distances the right extent `sx` and the up extent `sy` of that
box need:
`distance = max(sy * 1.2 / tan(vfov/2), sx * 1.2 / tan(hfov/2))`, where `vfov`
is the vertical FOV (see [FOV and Aspect Ratio](#fov-and-aspect-ratio)) and
`tan(hfov/2) = tan(vfov/2) * aspect`. The distance has no lower clamp. The
camera is placed `distance` behind the centre of the box along the view
direction, and `target_distance` is set to `distance`, so the orbit target
lands on that centre.

The points are measured from one of the points rather than from the camera.
Only the camera's orientation enters the fit, and measuring from a camera far
from the points (one left framing a node drawn at a huge scale) would round
away the differences between them. A camera whose position, orientation, up
direction or orbit distance is not finite has no orientation to keep, so it is
framed from the default starting camera with its own field of view, and the
fit brings it back to a view that draws.

The 1.2× margin provides comfortable framing with some space around the points.

### Points at Infinity

A point at infinity (`w = 0`) stores a unit direction, not a position, so it
**never contributes a position to the framing**. The framing paths (`Z`, the
Scene panel's per-node *Zoom to Fit*, the first-show framing and the MCP
`set_view {fit}`) all read a node through `scene::FitPoints::of`, which splits
its live points into the finite positions and the bearings of the points at
infinity, each put through the node's transform (a bearing through its rotation
alone, as the renderer draws it).
[`ViewportCamera`](../../crates/sfm-explorer/src/viewer_3d/camera.rs)`::compute_fit`
([`viewer_3d/framing.rs`](../../crates/sfm-explorer/src/viewer_3d/framing.rs))
then decides:

- **There are finite points.** They are framed by the algorithm above, and the
  bearings are ignored. A reconstruction that mixes the two is framed on the
  part of it that has a place.
- **There are only points at infinity**, which is a panorama: nothing has a
  place to frame. The camera moves to the
  [initial camera position](#initial-camera-position) and keeps its target
  distance, and turns to look along the **framing bearing** of the points.
- **There is nothing**, and nothing moves.

The framing bearing is the mean direction of the bearings when they have a
clear one, and the centre of their largest cluster when they do not
([`viewer_3d/framing.rs`](../../crates/sfm-explorer/src/viewer_3d/framing.rs)):

- The **mean resultant length** `R = |Σ bᵢ| / n` measures how concentrated the
  unit bearings are: 1 when they all agree, near 0 when they are spread around
  the sphere. When `R ≥ 0.5` the mean direction `Σ bᵢ / |Σ bᵢ|` is used. The
  threshold is the value for directions spread evenly over a hemisphere
  (directions spread evenly over a cap of half-angle θ have
  `R = (1 + cos θ) / 2`), so the mean is used exactly when the bearings sit
  within about half the sphere. Past that, the mean of a 360° pan or of two
  opposite clusters is a short vector whose direction is decided by small
  differences in where the points happen to fall, and can point at empty sky.
- Otherwise the framing bearing is the direction whose **30° neighbourhood
  holds the most bearings**. The candidates are the bearings themselves, at
  most 512 of them taken at an even stride through the list, each counted
  against every bearing; the first candidate with the largest count wins, and
  the answer is the normalized mean of the bearings in its neighbourhood. A
  60° cone is a little wider than the default 45° field of view, so the
  cluster chosen is the one that fills most of the view. The choice depends
  only on the bearings and their order, so the same reconstruction always
  frames the same way.

**Maintain Z-up.** The finite framing keeps the camera's orientation, so it
does not change the roll. The panorama framing derives a new orientation from
the bearing, so it sets `world_up` too: to +Z when
[Maintain Z-up](#maintain-z-up) is on, so the view is level the moment it
lands, and to the current `world_up` when it is off, as the finite framing
keeps it. A bearing straight up or straight down has no level to keep, and
takes the arbitrary roll `Camera::orientation_from_forward` gives it.

### View Through Selected Camera

When a camera frustum is selected, pressing Z sets the viewport camera to
match that frustum's pose — position, orientation, and field of view —
effectively "looking through" that camera. The camera's photograph is
displayed as a full-resolution background image. Pressing Z with nothing
selected returns to the normal zoom-to-fit behavior.

See [camera-views.md](camera-views.md#viewing-through-a-camera)
for the full camera view specification including FOV best-fit, background
image rendering, and `,`/`.` navigation between cameras.

Outside camera view, `,`/`.` still step through images by moving the
selected image back/forward (wrapping at the ends); the 3D viewport stays
put and only the selection changes. Those two keys are handled for the whole
window rather than by the viewport, so they work whichever panel is in front;
see [camera-views.md](camera-views.md#where-the-keys-are-handled).

## Rendering Details

### Near-Plane Line Clipping

Grid lines and axis lines are clipped against the camera's near plane to prevent
them from disappearing when one endpoint is behind the camera.

A segment with one endpoint behind the near plane is cut where it crosses the
plane, and only the part in front is projected; a segment entirely behind it is
not drawn. This keeps grid lines visible when the camera is close to the
ground plane.

### FOV and Aspect Ratio

`fov` is the field of view of the **shorter** viewport dimension. In
landscape, `fov` applies to the vertical axis. In portrait, `fov` applies to
the horizontal axis, and the vertical FOV is derived as
`atan(tan(fov/2) / aspect) * 2`. This way the same `fov` value gives a
consistent sense of "how much you can see" regardless of window shape.

The FOV is adjustable at runtime from the viewport HUD's Camera section
(10°–120°, default 45°; see
[viewport-hud.md](viewport-hud.md)). It can also be adjusted via FOV
zoom (see
[FOV Zoom](#fov-zoom)) — this is needed both for viewing through a
camera at its native FOV and for general-purpose field of view adjustment.

## Target Control (Alt Mode)

The orbit target is arguably the most important hidden state in orbit-camera navigation.
When it drifts away from what the user is looking at, orbiting feels broken — the camera
swings around an invisible point in empty space, zoom stops working ("zoom plateau"),
and the user loses spatial orientation. This section specifies explicit target control
via the **Alt modifier key**.

### Industry Context

Most 3D applications treat the orbit pivot as invisible state that users control
indirectly (frame selection, orbit-around-selection preference, etc.). A few do more:

| Application | Approach | Visual Feedback |
|-------------|----------|-----------------|
| Houdini | **Set Pivot on Tumble** (default) — auto-sets pivot to geometry under cursor when orbiting begins. Explicit set via Space+Z click. | Togglable crosshair at pivot location |
| 3ds Max | **Orbit Point of Interest** mode — orbit center follows cursor raycast. | Green dot (steering wheel), yellow trackball circle |
| Fusion 360 | Shift+MMB click to set orbit point. | Red dot at set location |
| CloudCompare | Dedicated **Pick Rotation Center** tool — click any point to set pivot. | Reticle icon indicates mode |
| Potree | **Double-click** on point cloud to set orbit center and zoom to it. | Colored circle at pivot (Earth Controls mode) |
| RealityCapture | **Double-click** to set scene pivot on point cloud. | Pivot widget at location |

### Design: Alt as the Target Control Modifier

**Alt** is chosen because:
- It is the standard 3D navigation modifier in the Maya/Cinema 4D/Houdini tradition
  (Alt+LMB = orbit, Alt+MMB = pan, Alt+RMB = dolly)
- It is ergonomically accessible as a thumb key while the hand is on the mouse
- It creates a clean mental model: "Alt = I'm thinking about the target"

### Activation and Visual Feedback

#### Holding Alt: Target Reveal

While Alt is held, the viewport renders a persistent **target indicator** at the current
target point. This serves two purposes: confirming where the target is, and providing a
spatial anchor for understanding the 3D structure around it.

#### The Target indicator checkbox

The HUD's **Target indicator** checkbox, in its Layers section
([viewport-hud.md](viewport-hud.md)), keeps the target indicator and supernova
effect visible without holding Alt, for keeping the target in view while
navigating normally. It is off at launch and is `AppState::show_target_indicator`,
which `set_viewer_3d_display` also sets
([mcp-server.md](mcp-server.md#get_viewer_3d_display--set_viewer_3d_display)).
Holding Alt still shows the indicator while Alt is held, because Alt+click sets
the target and the indicator shows where it stands before the click; and the
indicator still flashes for 0.3 s after the target moves.

It is a checkbox rather than a key gesture because a checkbox shows whether it
is on, and an agent can set it, which it could not do with two key presses timed
against each other.

**3D Shape at Target**:
- A small **rotating 3D compass** at the target point, slowly spinning to
  convey that it is a live interactive element
- The vertical axis is elongated/spiky (top spike 1.5, bottom spike 0.7)
  to clearly show the current `world_up` direction. The horizontal part
  is a filled compass-rose star with a 32-segment circular ring outline.
  Cardinal tips (N/S/E/W) extend to 1.25× the ring radius; intercardinal
  tips extend to 0.8×. See [point-cloud-rendering.md](point-cloud-rendering.md#3d-shape-rotating-compass)
  for full geometry details.
- **World-space size**: radius = tunable multiplier × `length_scale` (see
  [point-cloud-rendering.md](point-cloud-rendering.md#length-scale))
- Color: bright cyan or white with slight glow, distinct from point cloud colors
- Rendered with depth testing against the scene (not overlaid), with depth-aware
  transparency:

  | Depth Relationship | Opacity | Description |
  |-------------------|---------|-------------|
  | In front of all geometry | 100% | Fully visible, unoccluded |
  | Just behind occluding geometry | 20% | Immediate drop on occlusion |
  | Further behind | 20% → 5% | Fog-like falloff based on the depth-buffer distance behind the occluder, scaled by a tunable multiplier |
  | Deep behind geometry | 5% (floor) | Never fully invisible |

- The fog falloff distance is set by the HUD's "Target fog" multiplier
  (default 10.0); see the implementation notes below

**Supernova Lighting Effect**:
- Create a spherical illumination effect centered at the target point that gives
  the surrounding point cloud a "supernova" or "star in a nebula" feel
- Each fragment's view-space 3D position is reconstructed from its UV coordinates
  and linear depth, then the true 3D distance to the target is computed. Points
  closer to the target in 3D space glow brighter, creating a real spherical
  falloff that reveals the local 3D structure of the point cloud around the target.
- The effect uses an inverse-square falloff: `r² / (dist² + r²)` where `r` is
  the target indicator radius (derived from `length_scale`). This creates a
  localized illumination that falls off with distance from the target and
  scales with the scene.
- Implementation: pass the target's view-space position (3 floats), plus
  `tan_half_fov` and `aspect` ratio to the EDL shader as additional uniforms.
  The fragment shader reconstructs view-space XY from UV + depth to compute
  the 3D distance. The result is additively blended after EDL shading.

### Target Movement Controls

While **Alt** is held, the standard navigation inputs are reinterpreted to move the
target instead of the camera. The core idea is a **dual orbit** symmetry:

#### The Dual Orbit Model

| Mode | What Moves | What's Fixed | Mental Model |
|------|-----------|--------------|--------------|
| Normal (no Alt) | Camera orbits around target | Target stays fixed | "I'm circling around this thing" |
| Alt held | Target orbits around camera | Camera stays fixed | "I'm standing still, looking around" |

This is the key insight: **normal orbit and Alt orbit are exact duals of each other**.
In normal mode, the camera moves on a sphere centered at the target. In Alt mode,
the target moves on a sphere centered at the camera. Both use the same spherical
coordinate math, just with the roles of camera and target swapped.

The Alt orbit is equivalent to a **nodal pan** (also called "look around" or "tripod
pan") — the camera pivots in place while the view direction sweeps across the scene.
The target slides to wherever the camera is now looking, at the current target distance.

**Why this pairing is powerful for navigation:**
- Switching between the two modes lets you explore a 3D scene while keeping
  track of where the camera is
- Normal orbit: "I've found something interesting, let me circle around it"
- Alt orbit: "I want to stay here and look around to find something interesting"
- The transition is seamless — release Alt and you're orbiting around wherever
  you were just looking. Hold Alt again and you're looking around from wherever
  you just orbited to.
- In a point cloud, this solves the common problem of the orbit pivot drifting:
  hold Alt, look at the area you care about, release Alt, orbit naturally

#### Full Control Mapping

| Input | Normal Mode | Alt Mode (Target Control) |
|-------|-------------|---------------------------|
| Two-finger drag / LMB drag | Orbit camera around target | **Nodal pan**: Target orbits around camera (camera pivots in place, view direction changes, target slides to new look-at point at current distance) |
| MMB drag | Pan camera and target together | (same as normal mode) |
| RMB drag / Scroll wheel / pinch | Zoom: move camera toward/away from target | **Target Push/Pull**: Move the target forward/backward along the view direction. Camera stays fixed, target distance changes. |
| Shift + two-finger drag / Shift + LMB drag | Pan camera and target together | **Pan**: Same as normal pan (camera and target translate together). The target indicator is visible because Alt is held. |

**Target Push/Pull** (Alt + Scroll) deserves specific attention: it directly solves the
"zoom plateau" problem. When you've zoomed in close and normal scrolling slows to a
crawl (because zoom speed is proportional to target distance), Alt+Scroll lets you
push the target deeper into the scene, effectively resetting the zoom range.

**Alt + Ctrl + Scroll**: An alternative binding for target push/pull, in case Alt+Scroll
conflicts with OS-level shortcuts on some platforms.

#### Nodal Pan Implementation

Nodal pan is the dual of orbit. Orbit keeps the target fixed and moves the
camera on the sphere of radius `target_distance` around it. Nodal pan keeps the
camera fixed and turns the view direction, so the target, still
`target_distance` in front of the camera, moves on the sphere of that radius
around the camera. Both read the drag as a change of azimuth and polar angle
about `world_up`, at the same sensitivity and with the same clamp away from the
poles, and the target distance does not change.

The drag direction is the same in both modes: dragging right in normal mode
swings the camera right around the target; dragging right in Alt mode swings the
view direction right (target moves right relative to camera), which is the same
screen-space direction. This maintains the "grab and move" metaphor in both modes.

### Depth-Under-Cursor Auto-Targeting

The most common way users will want to set the target is "make the target be *that
point*" — the point they're looking at. This is the "click-to-set-pivot" pattern seen
in Houdini (Space+Z), CloudCompare (Pick Rotation Center), and Potree/RealityCapture
(double-click).

**Alt + Click** (single click, no drag):
1. Read the **linear depth buffer** at the cursor position
2. If a point is found at the cursor pixel (depth ≠ background), drawn as a
   splat or as a patch surfel:
   - Unproject the cursor position at that depth to get a 3D world-space point
   - Animate the target to the new point over ~200ms with ease-in/ease-out.
     Use spherical linear interpolation (slerp) for the camera orientation and
     smooth interpolation for position and target distance, so the transition
     feels like a fluid camera move rather than a snap.
   - Flash the target indicator at the destination to confirm the new location
3. If no point is at the exact cursor pixel, expand to a **3×3 pixel neighborhood**
   (or up to a configurable radius, e.g., 5px). Take the nearest valid depth within
   that window. This accommodates the sparse nature of point clouds where the cursor
   may fall between points.
4. If no point is found within the search window, do nothing (ignore the click).
   Do not move the target to an arbitrary depth — this would be confusing.

Alt + Click selects nothing. Alt is the 3D view's target-control modifier
([Target Control](#target-control-alt-mode)), and Alt + Click is a navigation
gesture like Alt + drag, not one of the clicks of
[interaction-rules.md](interaction-rules.md) G1, which select and never move the
3D view. So an Alt + Click on a point or a frustum leaves the selection as it
was, one on empty space clears nothing, an Alt double-click does none of a
double-click's actions (G2), and none of them writes an Action Log row
([action-log.md](action-log.md)). Selecting the point the target was set on is
a click without Alt (`apply_viewport_click` in
[app.rs](../../crates/sfm-explorer/src/app.rs)).

**Why depth buffer rather than kd-tree query?**
- The depth buffer is already rendered and available — no additional computation
- It naturally handles occlusion (you pick what you *see*, not what's behind it)
- It works at interactive frame rates regardless of point cloud size
- The existing `linear_depth` texture in the EDL pipeline provides exactly the
  data needed

### Interaction Flow Examples

#### Workflow 1: Click-to-target

1. **Load reconstruction** → camera frames all points, target is at the centroid
2. **Orbit and zoom** to get close to an area of interest
3. **Hold Alt** → target indicator appears, supernova effect reveals the target is
   still at the centroid, far behind the points the user is looking at
4. **Alt + Click** on a point in the area of interest → target animates smoothly
   to that point, flash confirms the new location, supernova effect now
   illuminates the local 3D structure around the clicked point
5. **Release Alt** → indicator and supernova fade, but the target remains at the
   new location
6. **Orbit normally** → camera now orbits smoothly around the point of interest

#### Workflow 2: Nodal pan to reorient

1. Orbiting around a building corner, want to look at a different face
2. **Hold Alt + drag** (nodal pan) → camera stays put, view sweeps across the scene
   to the other face of the building. Target slides to the new look-at point.
3. **Release Alt** → now orbiting around the new face
4. **Orbit normally** to examine the new area from different angles

#### Workflow 3: Depth adjustment

1. Zoomed into a dense area, but zoom has plateaued (target is too close)
2. **Hold Alt + scroll forward** → target pushes deeper into the scene
3. **Release Alt** → zoom range is restored, scrolling feels responsive again

#### Workflow 4: Fluid exploration (combining modes)

1. **Orbit** to circle around current target
2. **Hold Alt + drag** to look around from current position (nodal pan)
3. **Still holding Alt, click** on a distant feature → target jumps there
4. **Release Alt + orbit** around the new feature
5. Repeat — the alternation between "circle around" and "look around" gives
   complete spatial control without ever needing to hunt for a menu or tool

### Edge Cases and Fallbacks

| Scenario | Behavior |
|----------|----------|
| Alt held but no point cloud loaded | Show target indicator at current target (origin or last set). Supernova effect has nothing to illuminate. |
| Alt+Click on empty space (no depth) | Expand search to 3×3 neighborhood. If still nothing, do nothing — don't move the target. |
| Target pushed behind camera (negative distance) | Clamp target distance to a minimum of 0.1 (same as zoom minimum). |
| Target pulled very far away | Allow it — the user may want a very distant pivot for wide orbits. |
| Alt+Drag near edge of viewport | Standard behavior, no special casing needed. |
| OS intercepts Alt key (e.g., Alt activates menu bar on Windows) | On Windows the window's subclass procedure drops `WM_SYSCOMMAND` / `SC_KEYMENU`, so Alt does not activate the menu (`platform/windows.rs`). Alt+F4 and other system keys are unaffected. |

### Implementation Notes

**Shader changes (EDL pass)**:
- Add uniforms to the EDL shader: `target_view_pos: vec2<f32>` (XY),
  `target_view_z: f32`, `target_active: f32` (0.0 or 1.0),
  `tan_half_fov: f32`, `aspect: f32`
- When `target_active > 0.0`, reconstruct each fragment's view-space position
  from its UV and linear depth, compute the 3D distance to the target, and
  apply an inverse-square falloff for the glow intensity
- The result is additively blended onto the EDL-shaded color

**Depth buffer readback**:
- The `linear_depth` texture is already available for HUD/diagnostic purposes
- For Alt+Click, read back a small region (e.g., 5×5 pixels) around the click
  position. This can be done asynchronously with `wgpu::Buffer::map_async` to
  avoid stalling the GPU pipeline.
- Readback runs every frame for hover overlay; click handling uses the same result

**Target indicator rendering**:
- Render the rotating 3D compass (filled compass-rose star with a 32-segment
  circular ring plus vertical `world_up` spikes — see the shape description
  above and [point-cloud-rendering.md](point-cloud-rendering.md#3d-shape-rotating-compass))
  in a separate mini-pass or as part of the existing line rendering
  (original MVP design was a wireframe octahedron, since superseded)
- World-space size: radius = `target_size_multiplier` × `length_scale`
  (default `DEFAULT_TARGET_SIZE_MULTIPLIER` = 0.3, adjustable from the HUD's
  "Target size" slider)
- Apply a slow rotation (30°/sec around the world up axis) for visual life
- Use additive blending for the glow effect
- Depth-aware transparency: render with depth testing enabled, then compare
  fragment depth against the scene depth buffer. Opacity is 100% when unoccluded,
  drops to 20% when just behind geometry, and fades to a 5% floor
  (`shaders/target_indicator.wgsl`). The fade is measured as the reversed-Z NDC
  depth difference between the scene and the indicator fragment, reaching the
  floor at `0.1 × target_fog_multiplier / DEFAULT_TARGET_FOG_MULTIPLIER`, which
  is 0.1 at the default multiplier of 10.0 (`scene_renderer/uniforms.rs`). It
  does not scale with `length_scale`.

## Non-goals

Five navigation affordances are deliberately absent. None is blocked on
anything; each is listed with what it would cost or what it would need decided.

- **Zoom-to-cursor.** Zoom always moves along the view axis toward the target,
  never toward whatever is under the pointer. Zooming to the cursor would reuse
  the GPU depth readback that Alt+click target picking already performs, so the
  machinery exists; what it changes is the invariant that the target is the only
  thing zoom converges on.
- **A tilt/roll mouse-drag binding.** Tilt and roll are keyboard-only (Q/E).
  Every plausible drag modifier is already taken by orbit, pan, nodal pan or
  dolly — see [Tilt / Roll](#tilt--roll) for the candidates considered.
- **A dedicated FOV-zoom gesture in free navigation.** FOV zoom exists in camera
  view mode, where every zoom control adjusts FOV; outside it, FOV is reached
  through the HUD slider. [FOV Zoom](#fov-zoom) surveys why other 3D
  applications treat FOV as a camera property rather than a viewport gesture.
- **Configurable sensitivity.** The orbit, pan and zoom sensitivities are
  constants; there is no settings surface for them.
- **Inertial scrolling and saved camera positions.** Gestures stop when the
  input stops, with one exception: a two-finger pan on a Windows Precision
  Touchpad continues briefly after the fingers lift, because the
  DirectManipulation viewport is configured with translation inertia (see
  [windows-precision-touchpad.md](windows-precision-touchpad.md)).
  No viewpoint bookmarking exists.

## Windows Precision Touchpad Support

On Windows, two-finger pans and pinches on a precision touchpad reach the viewer
through the DirectManipulation API rather than through winit. How that API is
set up beside the winit window, and how a gesture is routed to the panel under
the cursor, is in
[windows-precision-touchpad.md](windows-precision-touchpad.md).
