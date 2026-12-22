# Findings: growth-passes

Findings made on branch `growth-passes` while trying to move growth
(`grow_reconstruction`) off the staged schedule and onto the adjustment in
passes, the growth row of the migration table in
`specs/drafts/bundle-adjustment-inclusion.md`. The move was not made: a rule
was found that answers the known blocker, the guard against a newly
force-accepted image, but growth on the passes still loses to the schedule on
synthetic captures with narrow baselines and long tracks. The measurements
were taken with scripts that are not in the repository, on a scratch build
that switched growth, and each candidate, by environment variable.

## Spec

**Growth on the passes collapses on a narrow-baseline capture with long tracks and many moved keypoints**
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs` (`bundle_adjust_in_passes`, the consensus start); its caller `grow_reconstruction` in `crates/sfmtool-core/src/geometry/reconstruction_growth.rs`, which therefore still runs `GROW_SCHEDULE` and `DEFAULT_SCHEDULE`; the draft's step 4, which waits on it.
- Problem: on a synthetic capture of 14 images on an arc of 72° (one fifth of a circle) around a cylinder of points, as growth's test orbit places them, with 0.2 px of noise, 30% of all keypoints moved to random pixels and three adjacent images seeded at their true poses, growth on the passes, with or without the rule of the next finding, ends with 6 to 9 images posed at median rotation errors of 26° to 169° on about half the draws, where the schedule registers all 14 within 0.83° on every draw. Draws registering all 14 images, of seeds 1 to 6:

  | Arc | Which images see a point | Points | Schedule | Passes with the rule |
  |---|---|---|---|---|
  | 72° | every image | 120 | 6 | 3 |
  | 72° | every image | 320 | 6 | 4 |
  | 72° | those within the cone of cos 0.4 | 120 | 6 | 3 |
  | 72° | those within the cone of cos 0.4 | 320 | 6 | 3 |
  | 180° | every image | 120 | 6 | 5 |
  | 180° | every image | 320 | 6 | 6 |
  | 180° | those within the cone of cos 0.4 | 120 | 6 | 3 |
  | 180° | those within the cone of cos 0.4 | 320 | 6 | 6 |
  | 360° | every image | 120 | 4 | 6 |
  | 360° | every image | 320 | 6 | 6 |
  | 360° | those within the cone of cos 0.4 | 120 | 6 | 4 |
  | 360° | those within the cone of cos 0.4 | 320 | 6 | 6 |

  The passes without the rule registered all 14 on 3 of 8 draws of the first row's capture (seeds 1 to 8), the rule on 4. With 20% moved, every draw of the 72° arc registered all 14 under all three. Followed through on one draw (72°, every point in every image, 120 points, seed 5): growth's refill places each point through every observation, moved keypoints included, so at the first growth adjustment, over six images, σ was 178.7 px. The consensus start read its first bound at 5σ, about 900 px, which every observation passes, lowered σ to 164.6 px and stopped, since σ fell by less than `settled_sigma_fall` (0.1) in that round; the first pass then rotated an image by 33°, and the passes ended `Degenerate` after two. Growth posed 6 of 14 at a median rotation error of 47°. The schedule's 30 px trim and 3 px loss scale held the same start: its first adjustment ended with a median residual of 208 px over the observations it was given, its points still placed through moved keypoints, and growth registered all 14 within 0.23°. This is the contaminated start of the draft's open question "A contaminated start", which the consensus start answers on the test data's tracks but not here: the start's bounds come down from σ only while σ falls by a tenth a round, and from a σ hundreds of times the noise it stops after one round. Not measured: whether real captures with short baselines and long tracks, such as a walking video, start growth this far from the noise.
- Proposed fix: a needs-decision item for the consensus start, not for growth. Candidates: keep lowering the bound while it is above the keypoints' own scale, however little σ fell; start the bound from a lower quantile of the residuals than the median; or re-triangulate every included point from its observations within a pixel bound before the first solve. Then repeat these runs and those of the next finding before switching growth.
- Effort: medium (a change to the passes' start, its tests and the measurements on every caller).
- Risk: medium — every caller of the passes runs the consensus start by default.

> _Status (2026-12-20): **Done** — each round of the consensus start reads its bound in the lower of σ at the residuals' median and σ at their lower quartile (`CONSENSUS_START_QUANTILE`, 0.25); the stopping test is unchanged. On the arc table above, growth on the passes with the rule of the next finding registers all 14 images on 67 of the 72 draws (the schedule 70, the median's bound 55), all 24 of the 72° arc; the 180° arc with 120 points in the cone stays at 3 of 6. Over the next finding's 50 runs and 48 further draws it holds 2318 images within 5° against the schedule's 2317 and 2278 with the median's bound; measurements in `specs/core/geometry/bundle-adjustment-measurements.md` § "The consensus start's bound from the lower quartile", branch consensus-start-stopping._

**The guard spares a force-accepted image: a rule that answers "Early in growth", measured but not built**
- Location: `crates/sfmtool-core/src/geometry/reconstruction_growth.rs` (`force_accept`, `adjust_images`); `crates/sfmtool-core/src/geometry/bundle_adjust.rs` (the staged loop's trim, through which `bundle_adjust_solve` applies its guard); `specs/drafts/bundle-adjustment-inclusion.md` § "Open questions", "Early in growth".
- Problem: the draft leaves open whether the guard should spare a newly posed image. These runs answer it on the test data's tracks. Method: as `specs/core/geometry/bundle-adjustment-measurements.md` § "The consensus start on the passes": `grow_reconstruction` at its defaults on one camera's tracks of the seoul bull solve file (against `_v02`), the seoul bull `_v01`, the seattle `_v01`, Kerry Park `_v02` camera 0 and the dino `_v01`, three images seeded at their poses, 0% and 10%, 20% and 30% of keypoints moved with the draws of seeds 7, 8 and 9: 50 runs, 1690 images. The growth adjustments ran at most three passes, the finishing adjustment the default passes, both with the consensus start. An image is counted within 5° when its rotation is within 5° of the ground truth's after a similarity fitted to the nearer half of the camera centres.

  | Run | Registered | Within 5° | Runs registering every image | Time, all runs, one of each |
  |---|---|---|---|---|
  | The schedule | 1639 | 1560 | 37 | 117 s |
  | The passes | 1600 | 1592 | 37 | 59 s |
  | The passes, the guard sparing the force-accepted image | 1634 | 1607 | 41 | 79 s |
  | The same, eight passes in each growth adjustment | 1632 | 1602 | 41 | 130 s |
  | The passes, σ floored at 0.5 px in every solve | 1626 | 1601 | 41 | 63 s |
  | The passes, σ floored at 1.5 px in every solve | 1645 | 1630 | 43 | 136 s |
  | The passes, the force-accepted image's observations protected, loss scale ×1 | 1684 | 1484 | 44 | 163 s |

  By tracks (registered, within 5°): seoul bull solve file 133, 108 under the schedule, 109, 102 under the passes and 125, 118 with the guard sparing the image; seoul bull `_v01` 166, 119; 148, 147; 164, 146; seattle 257, 252; 254, 254; 255, 254; Kerry Park 235, 233; 239, 239; 240, 239; dino 848, 848; 850, 850; 850, 850. On the clean tracks the rule changed no result. What the stops were: the force-accepted images that the passes rejected had no P3P consensus and were posed by the neighbour-initialised fallback at a median residual of 18 to 50 px, at most 12% of their observations within 3 px (seoul bull `_v01` at 30%, seed 8, image 8: 43 px, none within 3 px). At σ of 0.14 to 0.15 px the guard, 20σ, left nearly all of them out of the verification adjustment, the image was classed stuck, and the resection of stuck images found too few correspondences or no consensus, so it ended with 0 to 5% of its observations within 3 px, under the acceptance bar; the schedule's 30 px trim brought the same image to 33% and kept it. Sparing the image's observations from the guard, and from nothing else, in the verification adjustment alone gives the passes their points to move, and keeps or betters the schedule's count within 5° on every set of tracks, and on every run but one (seattle at 30%, seed 7: 22 against 23). It also accepts wrong poses where the schedule does: on the seoul bull `_v01` at 30% with seed 9 both end with no image within 5°, where the passes without the rule posed 9 within 0.5°. Protecting the image's observations instead (the kernel's `protected` mask through the whole passes) lets the image fit by moving its own points, which no step can then set aside, and accepts wrong poses (1484 within 5°, median rotation errors up to 173° on a run). Sparing every image posed since the last adjustment, in every growth adjustment, did no better than the schedule on 47 of the runs (1309 within 5° against its 1307 and the rule's 1352) and took longer (160 s against 102 s and 64 s). A σ floor of 1.5 px held the most images, but is a fixed pixel scale on every solve and the slowest, and 0.5 px fell below the schedule on the seoul bull solve file (101 within 5° against 108).

  Building the rule needs an argument the solve does not have: a mask of observations the guard spares, without the protected observations' wider loss scale and without their exemption from the decision steps, through the staged loop's trim, `bundle_adjust_solve`, `bundle_adjust_in_passes`, `PointSubsetAdjustmentOptions` and their bindings.
- Proposed fix: once the previous finding is fixed, build the rule as above, with growth's options keeping the schedule reachable explicitly, and repeat both sets of runs; answer the draft's "Early in growth" with them.
- Effort: medium.
- Risk: low on its own — it changes only the verification adjustment of a force-accept.

> _Status (2026-12-21): **Done** — the rule is built: a `guard_spared` mask through the staged loop's trim, `bundle_adjust_solve`, `bundle_adjust_in_passes`, `PointSubsetAdjustmentOptions` and their bindings, a wrong length refused, and growth's adjustments run on the passes (at most three in each growth adjustment, the default passes in the finishing one), a force-accept's verification adjustment sparing the new image's observations; the schedule stays reachable through `GrowOptions::schedule`. Over the 50 runs and 48 further draws the passes hold 2327 images within 5° against the schedule's 2317, register 2522 against 2473 and every image on 69 runs against 57; on the arcs 67 of 72 draws register every image against 70. The draft's "Early in growth" is answered for the guard; measurements in `specs/core/geometry/bundle-adjustment-measurements.md` § "Growth on the passes", branch growth-on-passes._

**The point-subset adjustment's measurement table predates the consensus start**
- Location: `specs/core/geometry/point-subset-adjustment.md` § "Measurements", the first table.
- Problem: the table's "after" column gives the passes' inlier fractions on the test scenes as 0.633, 0.950, 0.632, 0.973, 0.833 and 0.924. The same scenes run on `main` (the harness of step 3c-i, at the default passes with the consensus start) give 0.630, 0.950, 0.629, 0.972, 0.832 and 0.924, and the passes' σ and set-aside counts differ too (Kerry Park uncapped: 20 observations and 1 point set aside, against the table's 11 and 2). The table was taken in step 3c-i, before the consensus start existed, and the start sets aside most of those observations (19 of Kerry Park's 20); the step at several focals has the same gap, Kerry Park's fractions now 0.05, 0.14, 0.93, 0.27 and 0.13 against the table's 0.06, 0.14, 0.94, 0.21 and 0.07 under "one bound".
- Proposed fix: run the tables' scenes again at the current defaults and replace their passes columns, saying which defaults they were taken at.
- Effort: small.
- Risk: none (spec only).

**A force-accepted image is not posed by P3P within 4 px, as two specs say**
- Location: `specs/core/geometry/bundle-adjustment-measurements.md` § "Growth and the rotation initialisation on the passes" ("A force-accepted image is posed by P3P within 4 px") and § "The consensus start on the passes" ("a force-accepted image is posed by P3P within 4 px"); `specs/drafts/bundle-adjustment-inclusion.md` § "Open questions", "Early in growth" ("an image a force-accept has just posed by P3P at 4 px").
- Problem: every force-accept followed through on the seoul bull tracks (solve file at 10% and 20%, `_v01` at 30%) had no P3P consensus: `resect_one` fell back to refining from the poses of covisible neighbours, and the pose it kept had a median residual of 18 to 50 px over the image's correspondences, none to 12% of them within 3 px. A P3P consensus within 4 px is the case the force-accept's consensus test was written for, and the force-accepts in growth's synthetic tests, which have one, were kept under the passes with and without the rule of the previous finding; the specs name the wrong mechanism for the stops they describe.
- Proposed fix: say in both places that the images growth rejected were posed by the neighbour-initialised fallback, tens of pixels off, as the previous finding measures.
- Effort: small.
- Risk: none (specs only).

> _Status (2026-12-21): **Done** — both sections of `bundle-adjustment-measurements.md` and the draft's "Early in growth" now say the force-accepted images growth rejected had no P3P consensus and were posed by the neighbour-initialised fallback, tens of pixels off, and § "Growth on the passes" gives the numbers, branch growth-on-passes._

**No test reads the consensus start's second round at the quartile its first round left**
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs` (`run_consensus_start`, the line `quartile_sigma = trial.quartile_sigma_px;`); `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes/tests/consensus_start.rs`.
- Problem: each round after the first reads its bound in the lower of the σs the kept round before it left, at the median and at the lower quartile. With that line removed, so that every later round reads the start's quartile σ, all seven consensus-start tests still pass: in their scenes the first round brings the median's σ to the noise, and the lower of the two σs is then the median's either way. The case the line is for, a start whose median still reads mismatches after the first round, has no test.
- Proposed fix: a test scene where the first round leaves more than half the residuals as mismatches, asserting the second bound against the σs read at the first round's state.
- Effort: small.
- Risk: none (a test only).
