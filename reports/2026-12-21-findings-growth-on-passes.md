# Findings: growth-on-passes

Findings made on branch `growth-on-passes` while moving growth
(`grow_reconstruction`) onto the adjustment in passes, with a force-accept's
verification adjustment sparing the new image's observations from the guard.

## Spec

**Growth on the passes holds fewer images than the schedule on the seoul bull solve file's tracks and on three arc captures, and ends two clean starts further off**
- Location: `crates/sfmtool-core/src/geometry/reconstruction_growth.rs` (`grow_reconstruction`, its adjustments through `run_grow_ba`); `specs/core/geometry/bundle-adjustment-measurements.md` § "Growth on the passes".
- Problem: over the 98 measured runs growth on the passes holds as many images within 5° as the schedule (2327 against 2317), but not on every set of tracks. Over the 22 runs on the seoul bull solve file's tracks (0% to 30% of keypoints moved, seeds 7 to 15) it holds 181 within 5° against the schedule's 210; the runs that differ end in different places draw by draw, the largest loss being the draw of seed 13 at 20%, where the schedule registers all 17 within 5° and the passes 12, none within 5°. On growth's synthetic arc captures with 30% of keypoints moved, the 180° arc with 120 points seen within the cone of cos 0.4 registers every image on 3 of 6 draws against the schedule's 6 (though the schedule ends only 3 of them within 1°), the 180° arc with 120 points seen by every image on 5 against 6, and the 360° arc with 120 points in the cone on 5 against 6 (none within 1° under either). With no keypoint moved, every image registers under both, but the seoul bull `_v01`'s worst rotation error is 1.36° against 0.42° and Kerry Park camera 1's median centre error 18.2 mm against 7.4 mm. Not followed through: which step of the passes, or which force-accept, loses the images on those draws, and why the two clean starts end further off.
- Proposed fix: follow the seoul bull solve file's draw of seed 13 at 20% and the 180° arc's failing draws through the passes' reports, as the findings file of branch `growth-passes` did for the guard, and decide whether a change to growth's pass limit or to the consensus start holds them.
- Effort: medium (investigation, then a measured change).
- Risk: low until a change is made; any change to the passes reaches every caller.

**A force-accept's guard sparing also spares the image's mismatches, and on a synthetic sweep with mismatches near their features it costs about as many images as it brings in**
- Location: `crates/sfmtool-core/src/geometry/reconstruction_growth.rs` (`force_accept`, its `guard_spared` mask); `specs/core/geometry/grow-reconstruction.md`.
- Problem: the mask spares every observation of the force-accepted image, its mismatches with the rest, so they enter the verification adjustment under the loss alone. Measured with the fixture of the test `a_force_accepted_image_the_fallback_poses_off_is_brought_in` (an image at a neighbour's centre, turned from it about the vertical, with 10 good observations and 12 displaced from their features), over seeds 1 to 8, comparing growth with the mask against growth with `None` in its place: with the mismatches 20 to 60 px off and the turn 8°, 10° or 12°, of the 22 draws that reached a force-accept the sparing kept the image where the unspared adjustment rejected it on 4, and rejected it where the unspared adjustment kept it on 6; with the turn 8° or 12° and the mismatches 30 to 80 px off, 5 and 4 of 16; 50 to 120 px off, 6 and none of 16. Not followed through: how the unspared adjustment brings the image in on the draws it keeps (the passes' resection, or residuals already under the guard), and whether the spared mismatches are what pull the spared adjustment off on those draws.
- Proposed fix: decide whether the force-accept should spare only the observations its resection's pose, or the neighbour's, puts within some bound, or the consensus where it has one, and measure the choice on the test data's force-accepts, where the sparing was introduced, as well as on this sweep.
- Effort: medium (a measured change).
- Risk: low until a change is made; the sparing decides which images a force-accept keeps.
