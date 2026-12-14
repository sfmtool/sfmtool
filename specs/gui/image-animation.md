# Image Animation & Playback

The image browser can play a reconstruction's images in sequence, like video.
A transport in the browser's navigation minibar and a small set of keyboard
shortcuts start, stop, step and re-speed the playback; each frame it advances
becomes the window's selected image, so the 3D viewport and the detail panels
follow along. Reconstructions built from video are the common case, and
watching the sequence run is how continuity problems — a jump, a drift, a
stretch of bad tracking — announce themselves.

## Problem

The GUI image browser shows a static strip of thumbnails. For video-sequence SfM reconstructions
(the primary use case), there is no way to play through frames sequentially to visually inspect
the reconstruction quality over time. Users must click through images one by one.

Animation playback is particularly useful for:
- Verifying camera trajectory continuity (spotting jumps or drift)
- Inspecting feature tracking quality across frames
- Reviewing reconstruction coverage as the camera moves
- Comparing camera view mode backgrounds across the sequence

## Design

`AnimationState` and `PlayDirection`, the keyboard handling, and the minibar
transport — the play/pause button and the FPS label — all live with the browser
panel in
[image_browser.rs](../../crates/sfm-explorer/src/image_browser.rs). What
[dock.rs](../../crates/sfm-explorer/src/dock.rs) owns is the other end: it reads
`request_camera_switch` off the browser's response and performs the camera
switch.

### Playback State

The image browser holds an `AnimationState` that tracks:
- Whether playback is active (`playing: bool`)
- Playback direction (`direction: PlayDirection` — Forward / Backward)
- Frames per second (`fps: f32`, default 10.0, range 1-60)
- The time of the last frame advance (`last_time: f64`), set when playback starts and at each
  advance
- Whether to loop at sequence boundaries (`looping: bool`, default true)

### Controls

**Keyboard shortcuts** — handled inside `ImageBrowser::show()` via `ui.input(|i| i.key_pressed(...))`
following the existing pattern used by `viewer_3d/input.rs`. They are read only while no text
input or number box has the keyboard (`!ctx.egui_wants_keyboard_input()`, the arbitration every
window-wide key uses), so a space typed into a measurement's label is a space and the arrows move
the field's cursor rather than stepping the strip. `[` and `]` are also the 3D Viewer's
reconstruction step, which reads them under the same arbitration while its tab is shown, so while
both tabs are shown one press both changes the rate and steps the reconstruction.

- `Space` — Toggle play/pause
- `Left Arrow` — Step one frame backward (also pauses if playing)
- `Right Arrow` — Step one frame forward (also pauses if playing)
- `[` — Decrease playback speed (halve fps, minimum 1)
- `]` — Increase playback speed (double fps, maximum 60)

**Minibar play controls** — Small transport controls rendered as an overlay on the left edge of
the navigation minibar (no width reduction of the barcode):
- Play/Pause button (triangle / double-bar icon drawn with egui painter)
- FPS indicator label (e.g. "10 fps")

### Playback Behavior

1. **Frame advance**: Times are read from egui's input time, `ui.input(|i| i.time)`, the
   wall-clock time of the frame being drawn, not from `stable_dt`, which is smoothed. While
   playing, each drawn frame compares its time with `last_time`. When at least one frame
   interval, 1 / *fps*, has passed, playback steps one image, emits the selection change, and
   sets `last_time` to this frame's time; otherwise it does nothing that frame. Each interval
   is therefore counted from the frame that stepped, and an advance can happen only in a drawn
   frame, so the interval is rounded up to the next drawn frame. While playing, the image
   browser asks for a redraw every frame, so frames are drawn as fast as the window's surface
   presents them. That depends on the surface's present mode, the first one the GPU adapter
   lists: on Metal it is `Fifo`, which waits for the display; on DX12 it is `Mailbox`, which
   does not; on Vulkan it is whichever the driver lists first. The rate is at most the set
   rate, and lower when 1 / *fps* is not a whole number of the window's frame periods: when
   frames are drawn at a 60 Hz display's rate, a 40 fps setting steps every second frame, at 30
   fps; when they are drawn much faster than the set rate, each image is late by less than one
   of those frame periods. A late frame is not made up: after a stall of any length, such as a
   slow frame or a wait for a photograph (§ "Camera View Fly-Through"), the next drawn frame
   steps one image, never several, and the next interval starts from it, so playback skips no
   image.

2. **Auto-selection**: When no image is selected and play is pressed, start from image 0
   (forward) or the last image (backward).

3. **Boundary behavior**:
   - Looping: wrap from last to first (forward) or first to last (backward)
   - Non-looping: pause when reaching the boundary

4. **Camera view sync**: When in camera view mode and playback advances the selected image,
   use `switch_camera_view()` (instant, not animated) for all fps values. Instant switching
   produces a smooth flipbook effect since the sequential camera positions already provide
   visual continuity. Animated transitions would overlap and fight each other at typical
   playback speeds. The switch lands in the frame the image's photograph can be drawn, and
   playback holds on that image until it has (below).

5. **Interaction during playback**: Any manual thumbnail click, minibar click/drag, or keyboard
   frame step pauses playback. The user resumes with Space.

6. **Auto-scroll**: The existing auto-scroll logic (center selected thumbnail in view) already
   handles external selection changes, so animation will auto-scroll the strip.

7. **Reconstruction change**: Playback must pause when the reconstruction changes (cache
   invalidation resets `cached_image_count`, which is already detected). Reset animation state
   on invalidation.

8. **Edge cases**: Playback is a no-op when there are fewer than 2 images.

### Integration Points

- `ImageBrowser` carries the `animation: AnimationState` field
- Animation advances are reported through the existing `selection_changed: Option<Option<usize>>`
  field on `ImageBrowserResponse` (no separate field — it reuses the same data path as click
  selection, which already triggers auto-scroll and camera view updates)
- `ImageBrowserResponse` also carries `request_camera_switch: Option<usize>` — when playing in
  camera view mode it signals the instant, non-animated `switch_camera_view()`
- Keyboard handling lives inside `ImageBrowser::show()`, matching the existing pattern where
  each panel reads from egui's global input queue in its own `show()` method
- When playing, `ui.ctx().request_repaint()` is called to ensure continuous rendering

### Camera View Fly-Through

When camera view mode is active and animation is playing, each frame advance triggers an instant
camera switch via `switch_camera_view()` (the non-animated path used by `,`/`.` key navigation).
This produces a flipbook effect with smooth visual continuity from sequential camera positions.

Each switch changes the camera's pose and the photograph behind the view in one frame
([camera-views.md](camera-views.md) § "A step waits for its photograph"), so the 3D view never
draws one image's photograph from another's pose. While a switch waits for its photograph, the
browser is shown with `camera_view_switching` set and playback does not advance: it holds on the
image it stepped to, the selection already there and the 3D view still on the image before, until
the photograph is in the texture and the camera has moved onto it. The next advance comes once the
frame interval since the last one has passed and the switch has landed, whichever is later, so no
image is skipped and none is drawn with another's photograph. The frame rate is the set rate while
the photographs are read faster than it, as the read ahead of the next image usually makes them,
and the rate the photographs are read at while that is slower: each image is shown for 1 / *fps*
or the read time of the next image's level, whichever is longer, rounded up to the next drawn
frame as § "Playback Behavior" item 1 says. Outside camera view nothing waits, and each image is
shown for 1 / *fps* rounded up the same way.

A frame that advances onto an image with no pose leaves camera view with the viewport where it
stands, as a `,`/`.` step onto one does, and writes one failed Action Log row naming the image
([camera-views.md](camera-views.md) § "Viewing camera N (common operation)"); playback goes on
moving the selection, and switches no camera after that.

The `request_camera_switch` response field — distinct from `request_camera_view`, which triggers
animated entry into camera view mode — is what selects the instant switch path.

## Non-Goals

- Video export / screen recording
- Audio synchronization
- Variable-speed playback curves (ease in/out)
- Playback of a sub-range of frames (possible future extension)
