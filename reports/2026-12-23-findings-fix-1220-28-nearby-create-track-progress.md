# Findings from branch `fix-1220-28-nearby-create-track-progress`

Findings made while giving each stage of *Find Nearby Tracks* a share of the
progress bar, and *Create Track Here*'s keypoint reads a count, on branch
`fix-1220-28-nearby-create-track-progress`, outside that change.

## Spec

**`operation-progress.md` says the end of a phase moves the bar, and it does not**
- Location: `specs/gui/operation-progress.md` § "What the weights are, and are not", the first bullet: "A stage that reports nothing still advances the bar when it ends. The bar steps at every phase boundary, because something did finish."
- Problem: nothing moves the bar when a phase closes. `OpenPhase::close` in `crates/sfmtool-progress/src/lib.rs`, which a `Phase` guard's drop calls, sends `Event::Leave` alone, and `LiveState::record` in `crates/sfmtool-progress/src/live_state.rs` changes the fraction only on `Event::Fraction`. A silent stage moves the bar only where its caller reports the end of the stage's share with `set_fraction(1.0)`, as `state/open.rs`, `cluster_match/mod.rs` and, on this branch, `find_nearby_tracks` do. Before this branch a find with no `.sift` files closed several phases, six or more when no source ended the search early, and sent no `Event::Fraction` at all.
- Proposed fix: say in the bullet that the caller of a silent stage reports its end with `set_fraction(1.0)` on the stage's share. Having the guard's drop report it instead would be wrong wherever a phase is opened on a range that later stages share, since the bar would be full when the first of them closed.
- Effort: low for the sentence; checking which split stages never report their end is more.
- Risk: low.

## Hygiene

**The bar stands still while the cluster patches are read**
- Location: the `read cluster patches` phase in `run` in `crates/sfm-explorer/src/bench/nearby_tracks.rs` and in `crates/sfm-explorer/src/bench/track_at_pixel.rs`.
- Problem: neither operation gives the read a share of the bar, and it reports no fraction and cannot be cancelled until the file is read. On a copy of `dino_dog_toy` with up to 30,000 features per image it took 0.8 to 0.9 s in a *Find Nearby Tracks* run, longer than the read of the `.sift` files, which has a share.
- Proposed fix: give the read a share of the range that the find or the cascade now has whole, and report the end of that share when the file is read. A count or a cancel within the read needs a `&Progress` on `read_matches`.
- Effort: low for the share.
- Risk: low; only the bar changes.
