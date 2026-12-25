# Image Subset Consensus Measurements

This file records the measurements behind
[image-subset-consensus.md](image-subset-consensus.md): how close the
consensus of three runs of `bundle_adjust_image_subset_consensus` comes to a
full adjustment from the same start, against the worst of its single runs, how
well its flag finds the images it placed badly, and the work it does. They
also record the comparisons that chose the flag's units and multiple, the
reading of a stuck image and the seed count. They were taken when the function
was built, the second half of step 8 of
[drafts/bundle-adjustment-scaling.md](../../drafts/bundle-adjustment-scaling.md#steps),
with a script that is not in the repository, on the four test-data ground
truths (the seoul bull's `_v02`, the dino's, seattle's and Kerry Park's `_v02`
with its rig frames), on the 333-image walking video, on an early solve of a
143-image capture, and on two captures taken with rigs of two fisheyes, of 62
images in 31 frames and of 80 images in 40 frames. The walking video's file
was written by a development build whose colour model the reader does not
accept, so it was read from a copy without that section, which neither the
runs nor the adjuster read.

## The setup

The reference, the starts and the full adjustment are those of
[image-subset-adjustment-measurements.md](image-subset-adjustment-measurements.md#the-setup):
the stored state adjusted in full by `bundle_adjust_in_passes` at its
defaults, three starts with each rotation turned by about 0.2° and each centre
moved by about 0.5% of the extent, and the early solve from its stored poses
and from one perturbed start. From each start the consensus ran at its
defaults (seeds 0, 1 and 2, the run's defaults, a bound of 40 of the runs' σ)
at each size, in rig frames on the three rig captures.

**Badly placed.** The consensus poses are mapped onto the reference's by the
frame that best maps the images that have a consensus pose, fitted three
times, the last two over the 80% of them whose rotations agree best, so that a
badly placed image does not pull the frame. The single runs' poses are mapped
the same way, over the images each left fitting. An image's **error** is `f ·
(θ + ‖Δc‖ / d)` pixels against the reference: `θ` its rotation error, `Δc` its
centre error, `d` the median distance from its reference centre to the finite
reference points it observes and `f` the geometric mean of its focal lengths;
it is the displacement the consensus uses for its spread, with the reference
in place of the consensus. An image is **badly placed** where its error is
over 40 of the reference's σ, the noise level of the full adjustment: further
off than any loss scale of the passes reads as noise. The flag's **recall** is
the share of the badly placed images with a consensus pose that it flags, for
any reason; its **precision** the share of the flagged images with a consensus
pose that are badly placed. An image with no consensus pose (`Unplaced`) is
counted apart.

*Work* is counted as in
[image-subset-adjustment-measurements.md](image-subset-adjustment-measurements.md#the-setup),
summed over the three runs: Levenberg–Marquardt iterations and rows linearized
by the subsets' adjustments and by the other images' refinements. The
re-triangulation from the consensus poses adds no iteration of either.
Wall-clock times were taken on a machine heavily loaded by other work and are
a rough guide only, so none is given here and the work is compared by the
counts.

## The consensus

Ranges are over the three starts (one on the early solve). *Placed* are the
images with a consensus pose, of the images with an observation; *Too few,
spread, unplaced* the counts of each flag; *Rotation* the consensus's median
and worst image of the placed; *Worst single run* the range of the worst image
of the three runs, over every image with an observation, placed by the run or
not; *Badly placed found, flagged* the badly placed images the flag found of
those placed, summed over the starts, and the flagged placed images; *Inliers*
the observations within 5 σ of the runs at the end; *Full* the full
adjustment's work from the same starts.

| Capture | Subset | Placed | Agreed | Too few, spread, unplaced | Rotation: median, worst | Worst agreed | Worst single run | Badly placed found, flagged | Inliers | Iterations, rows | Full: iterations, rows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| seoul bull | 3 | 8 of 17 | 0 | 8, 0, 9 | 0.062°, 0.091° | – | 4.2–7.3° | 0 of 0, 24 | 1–7% | 376–537, 14–15 k | 20–29, 23–34 k |
| seoul bull | 6 | 15–16 | 0–3 | 9–10, 3–6, 1–2 | 0.22–0.40°, 4.9–14° | 0.11–0.16° | 4–13° | 16 of 16, 42 | 0–5% | 906–1,241, 49–115 k | |
| seoul bull | 10 | 17 | 2–17 | 0–2, 0–13, 0 | 0.043–0.13°, 0.17–0.40° | 0.17–0.19° | 0.34–1.2° | 3 of 3, 16 | 24–80% | 549–836, 77–175 k | |
| seoul bull | 16 | 17 | 17 | 0, 0, 0 | 0.014–0.024°, 0.061–0.11° | 0.061–0.11° | 0.083–0.11° | 0 of 0, 0 | 94–95% | 119–143, 74–93 k | |
| seattle | 3 | 9 of 26 | 0 | 9, 0, 17 | 0.010–0.013°, 0.014–0.017° | – | 3.7–7.2° | 0 of 0, 27 | 1–2% | 1,543–1,586, 45–52 k | 16, 37 k |
| seattle | 6 | 25–26 | 19–23 | 3–4, 0–3, 0–1 | 0.019–0.027°, 0.26–1.6° | 0.028–0.19° | 0.32–1.1° | 9 of 9, 15 | 67–75% | 1,498–1,594, 85–89 k | |
| seattle | 10 | 26 | 24 | 2, 0, 0 | 0.019–0.025°, 0.072–0.084° | 0.072–0.084° | 0.50–0.52° | 0 of 0, 6 | 91–92% | 1,047–1,183, 115–125 k | |
| seattle | 16 | 26 | 26 | 0, 0, 0 | 0.0053–0.0089°, 0.033–0.072° | 0.033–0.072° | 0.074–0.10° | 0 of 0, 0 | 95–96% | 703–762, 119–127 k | |
| dino | 3 | 51–65 of 85 | 0–24 | 24–27, 17–30, 20–34 | 0.042–0.082°, 0.24–1.5° | 0.049° | 0.79–5.6° | 104 of 104, 148 | 2–32% | 7,690–8,338, 382–386 k | 15–16, 349–373 k |
| dino | 6 | 64–73 | 33–62 | 9–30, 1–3, 12–21 | 0.009–0.012°, 0.11–0.13° | 0.022–0.064° | 1.2–26° | 8 of 8, 54 | 35–77% | 7,865–8,295, 0.9–1.2 M | |
| dino | 10 | 84–85 | 78–80 | 5–6, 0, 0–1 | 0.0090–0.0095°, 0.060–0.062° | 0.049–0.062° | 0.67–0.71° | 0 of 0, 16 | 88–89% | 7,069–7,350, 1.3–1.4 M | |
| dino | 16 | 85 | 84 | 1, 0, 0 | 0.0062–0.0065°, 0.047–0.051° | 0.047–0.051° | 0.12° | 0 of 0, 3 | 95% | 6,176–6,307, 1.5 M | |
| Kerry Park | 2 frames | 15–23 of 48 | 0–1 | 12–14, 3–9, 25–33 | 0.24–3.7°, 0.74–6.3° | 0.10° | 7.7–144° | 40 of 40, 57 | 2–4% | 4,017–4,637, 128–133 k | 40–100, 132–326 k |
| Kerry Park | 3 frames | 33–39 | 10–11 | 16–23, 5–6, 9–15 | 0.055–0.21°, 0.68–1.8° | 0.27–0.37° | 2.7–99° | 9 of 9, 77 | 7–14% | 3,406–3,569, 152–162 k | |
| Kerry Park | 6 frames | 48 | 48 | 0, 0, 0 | 0.031–0.038°, 0.12–0.18° | 0.12–0.18° | 0.65–2.9° | 0 of 0, 0 | 83–85% | 2,558–3,440, 193–701 k | |
| Kerry Park | 10 frames | 48 | 47–48 | 0–1, 0, 0 | 0.015–0.017°, 0.10–0.33° | 0.088–0.33° | 3.2–8.9° | 0 of 0, 1 | 90–92% | 2,199–3,148, 0.6–1.3 M | |
| walking video | 6 | 333 of 333 | 215–291 | 18–22, 23–96, 0 | 0.014–0.023°, 0.10–0.17° | 0.070–0.085° | 0.32–0.41° | 40 of 41, 212 | 30–48% | 29,359–29,861, 9.0–9.5 M | 60–106, 26.5–45.7 M |
| walking video | 33 | 333 | 333 | 0, 0, 0 | 0.0026–0.0033°, 0.016–0.019° | 0.016–0.019° | 0.023–0.030° | 0 of 0, 0 | 90% | 24,493–25,218, 29.2–32.5 M | |
| 62-image rig | 3 frames | 24–25 of 62 | 0 | 24–25, 0, 37–38 | 0.11–0.16°, 0.19–0.26° | – | 51–78° | 21 of 21, 73 | 2–7% | 5,863–6,975, 2.4–4.3 M | 86–137, 5.8–9.2 M |
| 62-image rig | 6 frames | 46–47 | 30–33 | 11–14, 2–4, 15–16 | 0.052–0.068°, 6.5–10° | 0.22–0.36° | 12–17° | 9 of 9, 46 | 44–54% | 4,529–4,990, 4.6–5.2 M | |
| 80-image rig | 4 frames | 80 of 80 | 58–61 | 14, 5–8, 0 | 0.29–0.31°, 2.0–2.4° | 0.44–0.52° | 1.1–1.2° | 26 of 26, 60 | 41–45% | 5,564–5,640, 8.8–10.4 M | 14, 3.0 M |
| 80-image rig | 8 frames | 80 | 80 | 0, 0, 0 | 0.11°, 0.54–0.56° | 0.54–0.56° | 0.89–0.90° | 0 of 0, 0 | 92% | 4,334–4,366, 13.1–13.7 M | |
| early solve, stored | 8 | 10 of 136 | 0 | 10, 0, 133 | 3.9°, 12° | – | 29° | 10 of 10, 10 | 76% | 1,588, 123 k | 180, 2.6 M |
| early solve, stored | 16 | 40 | 0 | 21, 19, 103 | 1.6°, 12° | – | 31° | 40 of 40, 40 | 47% | 3,619, 325 k | |
| early solve, stored | 33 | 67 | 0 | 39, 28, 76 | 1.1°, 6.3° | – | 12° | 67 of 67, 67 | 25% | 6,238, 1.2 M | |
| early solve, perturbed | 8 | 11 of 136 | 0 | 11, 0, 132 | 3.8°, 27° | – | 28° | 11 of 11, 11 | 0% | 1,819, 121 k | 180, 2.8 M |
| early solve, perturbed | 16 | 32 | 0 | 26, 6, 111 | 3.4°, 9.8° | – | 39° | 32 of 32, 32 | 2% | 3,958, 317 k | |
| early solve, perturbed | 33 | 67 | 0 | 37, 30, 76 | 2.1°, 12° | – | 21° | 67 of 67, 67 | 3% | 6,771, 1.5 M | |

**Where one run works, the consensus is closer than its worst run.** At 10
images on the dino and seattle, 16 on the seoul bull, 6 and 10 frames on Kerry
Park and 33 images on the walking video, every image or all but a few has a
consensus pose the runs agree on, the worst within 0.019° to 0.33°, where the
worst image of a single run was 0.023° to 8.9° off: on Kerry Park at 10 frames
a single run's worst image is 3.2° to 8.9° off and the consensus's 0.10° to
0.33°, and on seattle at 10 images 0.50° against 0.084°. (The worst of a
single run counts the images it did not place, which the consensus leaves to
the runs that did.) The images flagged there are few (2 on seattle and 5 to 6
on the dino at 10, flagged for too few runs) and none of them is badly placed.

**Below that, the flag finds the badly placed images.** Over every capture but
the early solve, every size and every start, the flag found 285 of the 286
badly placed images with a consensus pose; the one it missed is on the walking
video at 6 images. It flagged 877 images to find them, so a third of the
flagged images were badly placed: the flag is a list of images to look at
again, not of images known to be wrong. On the seoul bull at 6 images, the
consensus's worst image is 4.9° to 14° off, as a single run's is, and flagged,
and the images it agreed on are within 0.16°.

**Below that, the consensus itself can be worse than any of its runs.** On the
80-image rig at 4 frames the consensus's worst image is 2.0° to 2.4° off where
no single run's is over 1.2°, which was not traced to its cause. Those images
are flagged, and the worst agreed image is 0.44° to 0.52° off. A caller that
reads the poses without the flags does no better than one run there.

**The work** is about three single runs': on the dino at 10 images 1.3 to 1.4
million rows against 349 to 373 thousand for the full adjustment, on the
walking video at 33 images 29 to 33 million against 26.5 to 45.7 million. On
those two captures the refinements of the other images are most of it, through
a 6×6 system per image rather than the reduced camera system the full
adjustment factors. It is about three to four times the full adjustment's rows
on the seoul bull, the dino and seattle at the sizes that work, and on the
80-image rig 13 to 14 million against 3.0 million: on captures of this size
the consensus is not a cheaper way to the full adjustment's result.

### An early solve

On an early solve of a 143-image capture, from its stored poses and from a
perturbed start, the consensus does not place the capture at any size
measured, and its report says so. No image is agreed: 69 to 126 of the 136
images with observations have no consensus pose and keep their start poses,
and every image that has one is flagged, too few runs having placed it or its
runs having placed it far apart. Every one of those is badly placed, 1.1° to
3.9° off at the median and up to 27° at the worst, and the flag finds all of
them. The reference there is the passes' result, which the single run's
measurements found is not the minimum, so those errors are against an inexact
reference. At 8 images no run shares three placed images with the reference
run, which is then the only one aligned, so its 10 or 11 images are flagged
for too few runs. The call still ends `Placed`, since runs were placed; a
caller reads `agreed()`, which is zero, and `flagged(Unplaced)` to tell that
it did not place the capture. `inliers` alone does not tell it: from the
stored poses at 8 images 76% of the observations are inliers, because most
images keep the stored solve's poses and most points their rows.

## The threshold's units

The runs of the comparisons are those of the consensus above, extended to
seven seeds per start and size, with the consensus formed afresh for each
reading compared. Recall and precision are over the four test-data captures
and the walking video at every size and start, at three seeds, the early solve
counted apart because every image the consensus places there is badly placed.
*Runs' σ*: the spread over a multiple of σ measured by the runs, the unit
built; *reference σ*: over a multiple of the reference's σ, which a caller of
the consensus does not have; *median spread*: over a multiple of the median
spread of the capture's images. *Largest* reads each image's largest
displacement from the consensus pose in place of their median. An image too
few runs placed is flagged in every row.

| Unit | Multiple | Badly placed found (of 230) | Flagged | Found, largest | Flagged, largest |
|---|---|---|---|---|---|
| runs' σ | 20 | 230 | 990 | 230 | 1,383 |
| runs' σ | **40** | **229** | **697** | 230 | 992 |
| runs' σ | 80 | 189 | 510 | 191 | 786 |
| reference σ | 20 | 226 | 737 | 227 | 1,056 |
| reference σ | 40 | 192 | 517 | 193 | 799 |
| reference σ | 80 | 140 | 430 | 148 | 496 |
| median spread | 3 | 173 | 638 | 131 | 603 |
| median spread | 5 | 129 | 456 | 123 | 460 |
| median spread | 10 | 123 | 411 | 119 | 418 |

Of the 230 badly placed images, 116 are flagged for too few runs whatever the
unit. The unit relative to the median spread finds 57 of the other 114 at
best: where most images are loosely held, as on the walking video at 6 images
and the dino at 3, the median spread rises with them and the bound with it.
The reference's σ does no better than the runs' σ, which is below it at small
subsets, so the same multiple of it flags more. At 40 of the runs' σ the
median finds all but one badly placed image and flags 697 images, where the
largest displacement finds one more and flags 992; at 80 it misses 41. The
unit chosen is the runs' σ, the multiple 40, the statistic the median.

The multiple was chosen on these captures, against a definition of badly
placed that is itself 40 of the reference's σ. The two rig captures took no
part in the choice: there the flag found all 56 badly placed images, among 179
it flagged. The other candidate the draft names, each pose's standard
deviation predicted from its information block and σ, was not measured.

## The σ the runs refine at

The second reading refines each run's stuck images again at a σ measured over
the other images' residuals: the median residual norm, over 1.1774, of the
observations of the subset's points by the images whose refinement converged
fitting. That σ is not a noise level where the runs are loose. At the sizes
where one run works it was 1.2 to 1.7 times the reference's σ, and up to 2.7
times on the seoul bull; at the smaller sizes up to 31 times on the dino and
22 on Kerry Park; and on the early solve 2.3 to 9.2 times at 33 images and
thousands of times from some subsets of 8 and 16, where its stuck test passes
nearly any pose. At three seeds and the 40-σ bound:

| Reading | No consensus pose (of 4,110) | Badly placed with a consensus pose | Found | Flagged | Agreed |
|---|---|---|---|---|---|
| a stuck image is not placed by that run (built) | 335 | 230 | 229 | 697 | 3,078 |
| stuck images refined again at the other images' σ | 34 | 339 | 336 | 749 | 3,327 |

The second reading gives 301 more images a consensus pose, 109 of them badly
placed, and agrees on 249 more images, 6% of the images; it misses three badly
placed images where the first misses one. Nearly all of the gain is at sizes
below where one run works (91 images on Kerry Park at 3 frames, 83 on the
walking video at 6, 47 on the dino at 6, against 15 on the dino at 10), and on
the seoul bull and seattle at 6 images it agrees on 12 fewer. The first
reading needs no change to the single run and keeps the σ it refines at a
noise level, which matters most on an early solve, so it is the one built and
`bundle_adjust_image_subset` is unchanged.

## The seed count

The same runs at five and seven seeds:

| Seeds | No consensus pose (of 4,110) | Badly placed with a consensus pose | Found | Flagged |
|---|---|---|---|---|
| **3** | 335 | 230 | 229 | 697 |
| 5 | 234 | 190 | 170 | 661 |
| 7 | 154 | 216 | 197 | 805 |

More seeds place more images, but the flag finds a smaller share of the badly
placed ones (89% at five and 91% at seven, against all but one at three). The
flagged set does not settle as seeds are added at the sizes where images are
flagged: from three to five to seven seeds, the flagged images of one start
were 13, 15 and 20 on the dino at 6 images, 52, 52 and 81 on the walking video
at 6, and 51, 57 and 66 on the dino at 3. Adding seeds until the flagged set
stops changing would not stop where it matters, so the count is fixed at three
by default; the seeds are a list, so a caller can pass more.