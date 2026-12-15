# Findings: fix-1214-09-image-animation-spec

Findings made while correcting the image animation spec's account of the
frame advance, on branch `fix-1214-09-image-animation-spec`, outside that
change.

## GUI

**Image animation plays slower than the rate its label shows when frames are drawn at the display's rate**
- Location: `crates/sfm-explorer/src/image_browser.rs` (the frame advance in `ImageBrowser::show`, which sets `AnimationState::last_time = now` on each step); `specs/gui/image-animation.md` § "Playback Behavior" item 1.
- Problem: each interval is counted from the drawn frame that stepped, so 1 / *fps* is rounded up to a whole number of the window's frame periods, and a frame drawn a little early by timing jitter adds one more period. The surface takes the first present mode the GPU adapter lists (`get_default_config` in `crates/sfm-explorer/src/lib.rs`): `Fifo`, which waits for the display, on Metal, and on any Vulkan driver that lists it first. With frames drawn at a 60 Hz display's rate, the 40 fps and 32 fps settings that `]` reaches from the default 10 both step every second frame, at 30 fps, while the minibar label reads "40 fps" or "32 fps"; at 60 fps any frame that lands a fraction of a millisecond early halves the rate for that step. Where frames are drawn much faster than the set rate, as with DX12's first mode, `Mailbox`, the shortfall is small. Found by reading the code, not measured.
- Proposed fix: schedule each advance from the previous one's due time rather than from the frame that stepped (`last_time += 1 / fps`), restarting from the current frame's time when playback has fallen more than one interval behind, after a hold for a photograph, or on start, so a stall still steps one image; or decide that the rounded rate is wanted and have the label show the rate played. Either is a choice of how evenly the images are spaced against how closely the set rate is kept, which is why it is not made here.
- Effort: small.
- Risk: low; the hold for a photograph in camera view must still restart the schedule rather than step several times to catch up.
