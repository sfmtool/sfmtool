# Findings: camera-view-switch-with-photograph

Findings made while making a camera-view step change the pose and the
photograph in one frame, on branch `camera-view-switch-with-photograph`,
outside that change.

## Spec

**Image animation's frame advance is specified with a time accumulator the code does not have**
- Location: `specs/gui/image-animation.md` § "Playback State" (`accumulated_time: f64`) and § "Playback Behavior" item 1; `crates/sfm-explorer/src/image_browser.rs` (`AnimationState::last_time` and the frame advance in `ImageBrowser::show`).
- Problem: the spec says playback accumulates `dt` into `accumulated_time` and subtracts the frame interval on each advance, which would let a late frame be caught up by a shorter next interval. The code keeps `last_time`, steps once `now - last_time >= 1 / fps`, and sets `last_time = now`, so each interval is counted from the frame that stepped and a late frame is never caught up. The spec describes code that is not there.
- Proposed fix: describe `last_time` and the advance as the code does it, in the present tense, and drop the claim that timing is independent of the render frame rate (the interval is rounded up to the next frame).
- Effort: small.
- Risk: none (spec only).

> _Status (2026-12-14): **Done** — `specs/gui/image-animation.md` now describes `last_time` and the one-step advance counted from the frame that stepped, rounded up to the next drawn frame with no catch-up after a stall, and no longer claims timing independent of the render frame rate; the rate shortfall this causes is recorded in `reports/2026-12-14-findings-fix-1214-09-image-animation-spec.md`, branch `fix-1214-09-image-animation-spec`._

## GUI

**An eased entry into camera view asks for the photograph only when the ease ends**
- Location: `crates/sfm-explorer/src/viewer_3d/mod.rs` (`Viewer3D::enter_camera_view`, `animated_switch_camera_view`, `look_through_toward_feature`, which set `camera_view = None` for the ease), and `crates/sfm-explorer/src/app.rs` (`prepare_uploads`, which asks for the background only of the image camera view holds).
- Problem: during the ease of about 200 ms no background is asked for, so the photograph's header and level are first read in the frame the ease lands, and the view then shows the scene with no photograph for a read's time (tens of milliseconds for a 2040 x 1536 JPEG, longer for larger ones) before the photograph appears. It never draws a mismatched photograph; it is only later than it could be. Found by reading the code, not measured.
- Proposed fix: ask for the level of the image the ease goes to while it eases, as `prefetch_level` does for the neighbours of the image shown, so it is usually kept when the ease lands.
- Effort: small.
- Risk: low.
