# Findings: growth-observation-bounds

Findings made on branch `growth-observation-bounds` while giving growth's
adjustments (`grow_reconstruction`) bounds that suit a partial reconstruction.

## Spec

**The finishing adjustment's 5σ set-aside bound moves clean starts away from the ground truth**
- Location: `crates/sfmtool-core/src/geometry/reconstruction_growth.rs` (`finish`, at `AdjustmentPassesOptions::default()`); `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion.rs` (`MismatchOptions`, `TrackOptions`).
- Problem: with no keypoint moved, the finishing adjustment alone decides growth's answer: growth on the passes with the finishing adjustment on the schedule gave the schedule's answer to every printed digit on the seoul bull `_v01` and `_v02` and Kerry Park camera 1. The set-aside causes the difference: with nothing set aside, no guard and no consensus start, the seoul bull `_v01`'s worst rotation error was 0.46° and Kerry Park camera 1's median centre error 7.8 mm, against 1.36° and 18.2 mm at 5σ and 0.42° and 7.4 mm on the schedule; but with keypoints moved a finish that sets nothing aside fails, holding 776 images within 5° over 98 runs against 2327. A finish at 10σ gave 0.66° and 13.2 mm and held 2375. Grown on disjoint random halves of the tracks, 30 splits, its two answers differed in the median by 17.9 mm against 20.5 mm at 5σ on the seoul bull `_v01`, 10.7 against 18.7 mm on seattle and 44.0 against 49.7 mm on Kerry Park camera 0. All were measured before this branch's change to the growth adjustments, and not again with it. The observations over 5σ may fit badly because growth has no per-image camera adjustment, which the ground truths have; not checked.
- Proposed fix: measure a finishing bound of 10σ with this branch's growth adjustments, on the clean starts, their halves and the tracks with keypoints moved, and set it in `finish` if it holds.
- Effort: small (one setting, then the measurements).
- Risk: medium — the finishing adjustment decides growth's answer on every capture.

**Growth's resection and acceptance bounds are fixed counts of pixels**
- Location: `crates/sfmtool-core/src/geometry/reconstruction_growth.rs` (`P3P_MAX_ERROR_PX`, 4; `INLIER_PX`, 3); `crates/sfmtool-core/src/geometry/resect_images.rs` (`INLIER_PX`, `DEFAULT_MAX_CLUSTER_RESIDUAL_PX`); `crates/sfmtool-core/src/geometry/rotation_init.rs` (`RESECT_MAX_ERROR_PX`); `crates/sfmtool-core/src/geometry/rotation_only.rs` (`H_MAX_ERROR_PX`).
- Problem: the P3P consensus is found within 4 px, its refinement trimmed at 3 px, and an image accepted, gated and force-accepted by the share of its observations within 3 px, whatever the size of the image. 3 px is 1/160 of an image 480 px across and about 1/5400 of one of 200 megapixels, where a keypoint placed equally well relative to the image is tens of pixels off, so growth on such a capture would defer or reject images it registers on a smaller copy. The growth adjustments' own bounds are now in units of σ, of the image's own residuals or of the image's size. The draft `specs/drafts/bundle-adjustment-inclusion.md` § "Open questions", "Pixel bounds outside the solve", leaves open which of the resection's bounds move to units of σ, but does not name the image's scale. Not measured on a large capture.
- Proposed fix: decide the form of these bounds together, as a share of the image or in units of the measured noise, and check it by scaling a synthetic growth's image and errors together.
- Effort: medium (a design decision, then a measured change).
- Risk: medium — these bounds decide which images register, in growth, batch resection and the rotation initialisation.

**On one set of the hardest seoul bull draws growth registers more wrong images than before**
- Location: `crates/sfmtool-core/src/geometry/reconstruction_growth.rs` (`force_accept`, its acceptance bar); `specs/core/geometry/bundle-adjustment-measurements.md` § "Growth's guard and set-aside floor".
- Problem: on the seoul bull solve file's tracks with 30% of keypoints moved, 30 draws, growth now registers 219 images within 5° of the ground truth and 131 further off, against 189 and 49 before this branch's change. Without the set-aside floor, and with everything else as it is, it registers 231 and 42. On every other set of tracks measured the count of wrong images fell or did not change. On 60 further draws of the same tracks the count does not rise: 428 right and 254 wrong now, against 261 and 257 before. Most wrong images are in draws that fail as a whole: 102 of the 131 are in 8 draws with no image within 5°, against 36 of the 49 in 4 such draws before, and 194 of the 254 on the further draws, against 231 of the 257. Not followed through: why those draws fail, and whether their images come in through a force-accept whose bar, 0.35 of the median accepted inlier fraction, is low on these tracks.
- Proposed fix: trace the draws where the wrong images enter, and decide whether the acceptance bar or the floor should change; measure on all the tracks, since the floor is what gains on the same file at 10% and 20%.
- Effort: medium (investigation, then a measured change).
- Risk: low until a change is made.
