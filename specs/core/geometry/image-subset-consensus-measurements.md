# Image Subset Consensus Measurements

This file records the measurements behind
[image-subset-consensus.md](image-subset-consensus.md): how close the
consensus of three runs of `bundle_adjust_image_subset_consensus` comes to a
full adjustment from the same start, against the worst of its single runs, how
well its flag finds the images it placed badly, and the work it does. They
also record the comparisons that chose the alignment of the runs, the flag's
units and multiple, the reading of a stuck image and the seed count. They were
taken when the function was built, the second half of step 8 of
[drafts/bundle-adjustment-scaling.md](../../drafts/bundle-adjustment-scaling.md#steps),
with a script that is not in the repository, on the four test-data ground
truths (the seoul bull's `_v02`, the dino's, seattle's and Kerry Park's `_v02`
with its rig frames), on the 333-image walking video, on an early solve of a
143-image capture, and on two captures taken with rigs of two fisheyes, of 62
images in 31 frames and of 80 images in 40 frames. The walking video's file
was written by a development build whose colour model the reader does not
accept, so it was read from a copy without that section, which neither the
runs nor the adjuster read.

The tables below, but for those of [The runs' placement noise
level](#the-runs-placement-noise-level), were taken with each run's refined
images judged fitting or stuck at the subset's σ rather than at its [placement
noise level](image-subset-adjustment.md#the-placement-noise-level). All of them
were taken before a run refined the images it could not fit again from their
[carried poses](image-subset-adjustment.md#the-carried-poses), which lets some
runs place more images.

## The setup

The reference, the starts and the full adjustment are those of
[image-subset-adjustment-measurements.md](image-subset-adjustment-measurements.md#the-setup):
the stored state adjusted in full by `bundle_adjust_in_passes` at its
defaults, three starts with each rotation turned by about 0.2° and each centre
moved by about 0.5% of the extent, and the early solve from its stored poses
and from one perturbed start. From each start the consensus ran at its
defaults (seeds 0, 1 and 2, the run's defaults, a bound of 30 of the runs' σ)
at each size, in rig frames on the three rig captures.

**Two frames.** The consensus poses are compared with the reference's after
mapping them onto it, over the images that have a consensus pose, in two ways,
since which images count as misplaced depends on the frame. The **rotation
frame** takes its rotation from the images' orientations and then its scale
and offset from their centres, fitted three times, the last two over the 80%
of the images whose rotations agree best, so that a badly placed image does
not pull the frame. The **centre frame** is the similarity
`estimate_alignment` fits to the centres alone, three rounds keeping the best
80%, with its rotation applied to the orientations. The runs are aligned to
each other as the rotation frame is fitted, so the centre frame is the check
that is not fitted the same way. Rotation errors below are in the rotation
frame unless the text names the other; the single runs' poses are mapped into
it over the images each left fitting.

**Badly placed.** An image's **error** is `f · (θ + ‖Δc‖ / d)` pixels against
the reference: `θ` its rotation error, `Δc` its centre error, `d` the median
distance from its reference centre to the finite reference points it observes
and `f` the geometric mean of its focal lengths; it is the displacement the
consensus uses for its spread, with the reference in place of the consensus.
An image is **badly placed** where its error is over 40 of the reference's σ,
the noise level of the full adjustment: further off than any loss scale of the
passes reads as noise. It is counted in each frame. The flag's **recall** is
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
not; *Badly placed found* the badly placed images the flag found of those
there are, summed over the starts, first in the rotation frame and then in the
centre frame; *Flagged* the flagged placed images, summed over the starts;
*Inliers* the observations within 5 σ of the runs at the end; *Full* the full
adjustment's work from the same starts.

| Capture | Subset | Placed | Agreed | Too few, spread, unplaced | Rotation: median, worst | Worst agreed | Worst single run | Badly placed found, by the rotations; by the centres | Flagged | Inliers | Iterations, rows | Full: iterations, rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seoul bull | 3 | 8 of 17 | 0 | 8, 0, 9 | 0.062°, 0.091° | – | 4.2–7.3° | 0 of 0; 0 of 0 | 24 | 1–7% | 376–537, 14–15 k | 20–29, 23–34 k |
| seoul bull | 6 | 15–16 | 0–3 | 9–10, 3–6, 1–2 | 0.16–0.21°, 4.9–14° | 0.098–0.25° | 4.0–13° | 16 of 16; 32 of 38 | 41 | 2–9% | 906–1,241, 49–115 k | |
| seoul bull | 10 | 17 | 9–16 | 0–2, 1–6, 0 | 0.049–0.077°, 0.14–0.31° | 0.14–0.26° | 0.34–1.2° | 2 of 2; 2 of 2 | 10 | 49–84% | 549–836, 77–175 k | |
| seoul bull | 16 | 17 | 17 | 0, 0, 0 | 0.016–0.024°, 0.058–0.10° | 0.058–0.10° | 0.083–0.11° | 0 of 0; 0 of 0 | 0 | 94–95% | 119–143, 74–93 k | |
| seattle | 3 | 9 of 26 | 0 | 9, 0, 17 | 0.010–0.013°, 0.014–0.017° | – | 3.7–7.2° | 0 of 0; 0 of 0 | 27 | 1–2% | 1,543–1,586, 45–52 k | 16, 37 k |
| seattle | 6 | 25–26 | 20 | 3–4, 2–3, 0–1 | 0.017–0.023°, 0.27–0.83° | 0.024–0.044° | 0.32–1.1° | 10 of 10; 10 of 10 | 17 | 78–82% | 1,498–1,594, 85–89 k | |
| seattle | 10 | 26 | 24 | 2, 0, 0 | 0.017–0.021°, 0.066–0.076° | 0.066–0.076° | 0.50–0.52° | 0 of 0; 0 of 0 | 6 | 92–93% | 1,047–1,183, 115–125 k | |
| seattle | 16 | 26 | 26 | 0, 0, 0 | 0.0044–0.0081°, 0.024–0.073° | 0.024–0.073° | 0.074–0.10° | 0 of 0; 0 of 0 | 0 | 95–96% | 703–762, 119–127 k | |
| dino | 3 | 51–65 of 85 | 0–22 | 24–27, 19–24, 20–34 | 0.039–0.061°, 0.26–1.4° | 0.044–0.051° | 0.79–5.6° | 99 of 101; 85 of 85 | 143 | 3–33% | 7,690–8,338, 382–386 k | 15–16, 349–373 k |
| dino | 6 | 64–73 | 33–60 | 9–30, 1–4, 12–21 | 0.0091–0.011°, 0.10–0.12° | 0.026–0.062° | 1.2–26° | 8 of 8; 8 of 8 | 57 | 37–80% | 7,865–8,295, 0.9–1.2 M | |
| dino | 10 | 84–85 | 77–80 | 5–6, 0–1, 0–1 | 0.0089–0.0096°, 0.060–0.062° | 0.046–0.062° | 0.67–0.71° | 0 of 0; 0 of 0 | 17 | 88–90% | 7,069–7,350, 1.3–1.4 M | |
| dino | 16 | 85 | 84 | 1, 0, 0 | 0.0063–0.0065°, 0.048–0.053° | 0.048–0.053° | 0.12° | 0 of 0; 0 of 0 | 3 | 95% | 6,176–6,307, 1.5 M | |
| Kerry Park | 2 frames | 15–23 of 48 | 0–5 | 12–14, 2–4, 25–33 | 0.085–0.20°, 0.22–0.75° | 0.084–0.13° | 7.7–144° | 22 of 24; 29 of 30 | 49 | 3–7% | 4,017–4,637, 128–133 k | 40–100, 132–326 k |
| Kerry Park | 3 frames | 33–39 | 11–13 | 16–23, 4–5, 9–15 | 0.060–0.065°, 0.26–0.37° | 0.26–0.32° | 2.7–99° | 4 of 4; 5 of 5 | 73 | 15–21% | 3,406–3,569, 152–162 k | |
| Kerry Park | 6 frames | 48 | 48 | 0, 0, 0 | 0.031–0.033°, 0.14–0.17° | 0.14–0.17° | 0.65–2.9° | 0 of 0; 0 of 0 | 0 | 82–84% | 2,558–3,440, 193–701 k | |
| Kerry Park | 10 frames | 48 | 47–48 | 0–1, 0, 0 | 0.014–0.018°, 0.10–0.32° | 0.088–0.32° | 3.2–8.9° | 0 of 0; 0 of 0 | 1 | 90–92% | 2,199–3,148, 0.6–1.3 M | |
| walking video | 6 | 333 of 333 | 236–284 | 18–22, 30–75, 0 | 0.0095–0.010°, 0.10–0.12° | 0.060–0.077° | 0.32–0.41° | 7 of 7; 16 of 21 | 212 | 48–60% | 29,359–29,861, 9.0–9.5 M | 60–106, 26.5–45.7 M |
| walking video | 33 | 333 | 333 | 0, 0, 0 | 0.0025–0.0027°, 0.015–0.018° | 0.015–0.018° | 0.023–0.030° | 0 of 0; 0 of 0 | 0 | 90% | 24,493–25,218, 29.2–32.5 M | |
| 62-image rig | 3 frames | 24–25 of 62 | 0 | 24–25, 0, 37–38 | 0.11–0.16°, 0.19–0.26° | – | 51–78° | 21 of 21; 36 of 36 | 73 | 2–7% | 5,863–6,975, 2.4–4.3 M | 86–137, 5.8–9.2 M |
| 62-image rig | 6 frames | 46–47 | 29–32 | 11–14, 3–4, 15–16 | 0.053–0.064°, 6.4–10° | 0.14–0.22° | 12–17° | 9 of 9; 9 of 9 | 47 | 46–57% | 4,529–4,990, 4.6–5.2 M | |
| 80-image rig | 4 frames | 80 of 80 | 60–63 | 14, 3–6, 0 | 0.21°, 0.89–0.91° | 0.34–0.54° | 1.1–1.2° | 0 of 0; 0 of 0 | 54 | 63–66% | 5,564–5,640, 8.8–10.4 M | 14, 3.0 M |
| 80-image rig | 8 frames | 80 | 80 | 0, 0, 0 | 0.10–0.11°, 0.27–0.28° | 0.27–0.28° | 0.89–0.90° | 0 of 0; 0 of 0 | 0 | 93% | 4,334–4,366, 13.1–13.7 M | |
| early solve, stored | 8 | 10 of 136 | 0 | 10, 0, 133 | 3.9°, 12° | – | 29° | 10 of 10; 10 of 10 | 10 | 76% | 1,588, 123 k | 180, 2.6 M |
| early solve, stored | 16 | 40 | 0 | 21, 19, 103 | 1.4°, 13° | – | 31° | 40 of 40; 40 of 40 | 40 | 48% | 3,619, 325 k | |
| early solve, stored | 33 | 67 | 0 | 39, 28, 76 | 0.94°, 6.4° | – | 12° | 67 of 67; 67 of 67 | 67 | 25% | 6,238, 1.2 M | |
| early solve, perturbed | 8 | 11 of 136 | 0 | 11, 0, 132 | 3.8°, 27° | – | 28° | 11 of 11; 11 of 11 | 11 | 0% | 1,819, 121 k | 180, 2.8 M |
| early solve, perturbed | 16 | 32 | 0 | 26, 6, 111 | 3.3°, 9.5° | – | 39° | 32 of 32; 32 of 32 | 32 | 2% | 3,958, 317 k | |
| early solve, perturbed | 33 | 67 | 0 | 37, 30, 76 | 1.5°, 16° | – | 21° | 67 of 67; 67 of 67 | 67 | 3% | 6,771, 1.5 M | |

**Where one run works, the consensus is closer than its worst run.** At 10
images on the dino and seattle, 16 on the seoul bull, 6 and 10 frames on Kerry
Park and 33 images on the walking video, every image or all but a few has a
consensus pose the runs agree on, the worst within 0.015° to 0.32°, where the
worst image of a single run was 0.023° to 8.9° off: on Kerry Park at 10 frames
a single run's worst image is 3.2° to 8.9° off and the consensus's 0.10° to
0.32°, and on seattle at 10 images 0.50° to 0.52° against 0.066° to 0.076°.
(The worst of a single run counts the images it did not place, which the
consensus leaves to the runs that did.) The images flagged there are few (2 on
seattle and 5 to 7 on the dino at 10, nearly all for too few runs) and none of
them is badly placed in either frame.

**Below that, the flag finds most of the badly placed images.** Over every
capture but the early solve, every size and every start, the flag found 198 of
the 202 badly placed images of the rotation frame, and 232 of the 244 of the
centre frame. It flagged 854 images to find them, so about a quarter of the
flagged images were badly placed: the flag is a list of images to look at
again, not of images known to be wrong. The ones it missed, by capture:

- in the rotation frame, 2 on the dino at 3 images and 2 on Kerry Park at 2
  frames, 40 to 55 of the reference's σ off;
- in the centre frame, 6 on the seoul bull at 6 images, 5 on the walking video
  at 6 and 1 on Kerry Park at 2 frames. The walking video's are 41 to 45 of
  the reference's σ off and Kerry Park's 50. The seoul bull's are 45 to 95
  off, and are all of the images the runs agreed on there: they are within
  0.25° in the rotation frame and up to 1.1° off in the centre frame, so at
  that size no agreed image is well placed by the centre frame's count.

**The consensus can still be no better than its runs.** On the seoul bull at 6
images its worst image is 4.9° to 14° off, further than the worst of the
single runs' at two of the three starts (14° against 13°, 4.9° against 4.0°),
and is flagged. On the 62-image rig at 6 frames the worst is 6.4° to 10° off:
the three images furthest off there are placed by pairs of runs 1.6° to 14°
apart, or by one run, so no alignment of the runs corrects them; they are
flagged too. A caller that reads the poses without the flags does no better
than one run there.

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
runs having placed it far apart. Every one of those is badly placed in both
frames, 0.94° to 3.9° off at the median and up to 27° at the worst, and the
flag finds all of them. The reference there is the passes' result, which the
single run's measurements found is not the minimum, so those errors are
against an inexact reference. At 8 images no run shares three placed images
with the reference run, which is then the only one aligned, so its 10 or 11
images are flagged for too few runs. The call still ends `Placed`, since runs
were placed; a caller reads `agreed()`, which is zero, and `flagged(Unplaced)`
to tell that it did not place the capture. `inliers` alone does not tell it:
from the stored poses at 8 images 76% of the observations are inliers, because
most images keep the stored solve's poses and most points their rows.

## The alignment of the runs

The comparisons here and in the sections below are made by a script from the
single runs of the consensus above, extended to seven seeds per start and
size, with the consensus formed afresh for each choice compared. At the
settings built the script flags 682 images over the four test-data captures
and the walking video where the function flags 680, the two of difference on
the walking video at 6 images, and the two count the same badly placed images,
found and in all.

The counts are over the four test-data captures and the walking video at every
size and start, at three seeds and a bound of 40 of the runs' σ, the early
solve counted apart. *One similarity*: `estimate_alignment` over each common
image's centre and a point on its optical axis at the runs' own spread of the
centres. *Rotation first*: the chordal mean of the orientations' differences,
then the scale and offset from the centres, each trimmed, the one built.
*Joint trim*: the same two fits, over the 80% of the images with the least
displacement in rotation and centre together. *L1*: the same two fits, each
reweighted to the least sum of distances, with no trim.

| Alignment | Badly placed found, rotation frame | Badly placed found, centre frame | Flagged |
|---|---|---|---|
| one similarity | 229 of 230 | 284 of 301 | 697 |
| **rotation first** | 164 of 172 | 180 of 199 | 597 |
| joint trim | 164 of 170 | 183 of 204 | 601 |
| L1 | 164 of 173 | 172 of 186 | 586 |

Fitting the rotation first leaves a quarter fewer images badly placed in the
rotation frame and a third fewer in the centre frame, and flags 100 fewer. The
joint trim gives nearly the same counts for a second measure to choose. The L1
fit leaves fewer images badly placed in the centre frame, but on the early
solve, where every image the consensus places is badly placed, the runs then
agree on 11 images; with the trims they agree on none.

**Why one similarity misplaces a run.** A run's centres can err by more than
its orientations do, and a similarity fitted to the centres turns the run to
fit their errors; the points on the axes, placed at the centres' own spread
from them, do not outweigh those errors. On the 80-image rig at 4 frames, one
run's centres differ from the reference run's by 3.1% to 3.7% of the extent at
the median, and the one similarity turned that run by 1.8° to 2.1° from the
rotation its cameras' orientations give, where the two runs' orientations
differ by 0.42° to 0.44° at the median once that rotation is taken out. With
the run's centres replaced by the reference run's, the one similarity turned
it by less than 0.05°; with its orientations replaced instead, by 1.8° to
2.0°. The 12 images that only the turned run placed were turned with it, so
the consensus's worst image was 2.0° to 2.4° off where no single run's was
over 1.2°, and 26 of its images were badly placed in the rotation frame. With
the rotation fitted first the worst is 0.89° to 0.91° off, below the single
runs' 1.1° to 1.2°, no image is badly placed in either frame, and 60 to 63
images are agreed.

**Where it does not help.** On the 62-image rig at 6 frames the worst image
stays as far off and the 9 badly placed images stay so, since the runs that
placed them err there themselves. On seattle at 6 images 10 images are badly
placed in each frame, where the one similarity left 9 and 8, though the worst
is 0.83° off instead of 1.6°, and on the seoul bull at 6 the centre frame
counts 38 badly placed where it counted 31. On the dino at 3 images fewer are
badly placed, 101 instead of 104 in the rotation frame and 85 instead of 107
in the centre frame, but the flag, at the bound built, misses 2 of the 101
where it missed none at 40 of the runs' σ: the runs agree on two images they
share an error on. The early solve has no agreed image under either.

## The threshold's units

At three seeds and the alignment built, over the same captures, sizes and
starts. *Runs' σ*: the spread over a multiple of σ measured by the runs, the
unit built; *reference σ*: over a multiple of the reference's σ, which a
caller of the consensus does not have; *median spread*: over a multiple of the
median spread of the capture's images. *Largest* reads each image's largest
displacement from the consensus pose in place of their median. *Found* counts
the badly placed images found in the rotation frame, of 172, and in the centre
frame, of 199. An image too few runs placed is flagged in every row.

| Unit | Multiple | Found | Flagged | Found, largest | Flagged, largest |
|---|---|---|---|---|---|
| runs' σ | 10 | 172, 199 | 1,128 | 172, 199 | 1,539 |
| runs' σ | 20 | 171, 190 | 824 | 171, 193 | 973 |
| runs' σ | 25 | 170, 189 | 742 | 170, 192 | 892 |
| runs' σ | **30** | **168, 187** | **682** | 169, 192 | 835 |
| runs' σ | 40 | 164, 180 | 597 | 167, 186 | 747 |
| runs' σ | 60 | 149, 161 | 491 | 153, 168 | 617 |
| runs' σ | 80 | 142, 153 | 462 | 147, 162 | 558 |
| reference σ | 10 | 170, 191 | 893 | 170, 194 | 1,141 |
| reference σ | 20 | 155, 169 | 605 | 156, 176 | 781 |
| reference σ | 40 | 138, 146 | 458 | 145, 156 | 579 |
| reference σ | 80 | 118, 126 | 423 | 125, 134 | 446 |
| median spread | 2 | 137, 162 | 1,181 | 134, 154 | 1,260 |
| median spread | 3 | 130, 153 | 874 | 127, 144 | 853 |
| median spread | 5 | 120, 139 | 620 | 117, 131 | 603 |
| median spread | 10 | 113, 124 | 437 | 107, 115 | 422 |

Of the badly placed images, 102 of the 172 and 109 of the 199 are flagged for
too few runs whatever the unit. The unit relative to the median spread finds
35 of the other 70 and 53 of the other 90 at best: where most images are
loosely held, as on the walking video at 6 images and the dino at 3, the
median spread rises with them and the bound with it. The reference's σ does no
better than the runs' σ: where the two flag about as many images, 605 at 20 of
the reference's and 597 at 40 of the runs', it finds 155 and 169 against 164
and 180.

From 20 to 30 of the runs' σ the flag loses 3 badly placed images in each
frame and flags 142 fewer; from 30 to 40 it loses 4 and 7 more and flags 85
fewer, and from 40 to 60 15 and 19 more for 106 fewer. At 30 the largest
displacement in place of the median finds 1 and 5 more and flags 153 more. The
unit chosen is the runs' σ, the multiple 30, the statistic the median.

The multiple was chosen on these captures, against a definition of badly
placed that is itself 40 of the reference's σ. The two rig captures took no
part in the choice: there the function's flag found all 30 badly placed images
of the rotation frame and all 45 of the centre frame, among 174 it flagged.
The other candidate the draft names, each pose's standard deviation predicted
from its information block and σ, was not measured.

## The σ the runs refine at

The second reading refines each run's stuck images again at a σ measured over
the other images' residuals: the median residual norm, over 1.1774, of the
observations of the subset's points by the images whose refinement converged
fitting. That σ is not a noise level where the runs are loose. At the sizes
where one run works it was 1.2 to 1.7 times the reference's σ, and up to 2.7
times on the seoul bull; at the smaller sizes up to 31 times on the dino and
22 on Kerry Park; and on the early solve 2.3 to 9.2 times at 33 images and
thousands of times from some subsets of 8 and 16, where its stuck test passes
nearly any pose. At three seeds and the 30-σ bound:

| Reading | No consensus pose (of 4,110) | Badly placed found, rotation frame | Badly placed found, centre frame | Flagged | Agreed |
|---|---|---|---|---|---|
| a stuck image is not placed by that run (built) | 335 | 168 of 172 | 187 of 199 | 682 | 3,093 |
| stuck images refined again at the other images' σ | 34 | 295 of 307 | 358 of 394 | 762 | 3,314 |

The second reading gives 301 more images a consensus pose and leaves 135 more
badly placed in the rotation frame and 195 more in the centre frame. It agrees
on 221 more images, 5% of the images, and misses 12 and 36 badly placed images
where the first misses 4 and 12. Nearly all of the gain is at sizes below
where one run works (80 images on Kerry Park at 3 frames, 67 on the walking
video at 6, 34 on the dino at 6, 30 on seattle at 3, against 14 on the dino at
10); of the 30 on seattle at 3, 27 are badly placed in the centre frame, and
on the seoul bull at 6 and at 10 images it agrees on 6 fewer each. The first
reading needs no change to the single run and keeps the σ it refines at a
noise level, which matters most on an early solve, so it is the one built and
`bundle_adjust_image_subset` is unchanged.

## The seed count

The same runs at five and seven seeds:

| Seeds | No consensus pose (of 4,110) | Badly placed found, rotation frame | Badly placed found, centre frame | Flagged |
|---|---|---|---|---|
| **3** | 335 | 168 of 172 | 187 of 199 | 682 |
| 5 | 234 | 149 of 167 | 164 of 185 | 673 |
| 7 | 154 | 173 of 190 | 174 of 200 | 786 |

More seeds place more images, but the flag finds a smaller share of the badly
placed ones (89% in each frame at five, and 91% and 87% at seven, against 98%
and 94% at three). The flagged set does not settle as seeds are added at the
sizes where images are flagged: from three to five to seven seeds, the flagged
images of the first start were 14, 16 and 24 on the dino at 6 images, 66, 62
and 90 on the walking video at 6, and 20, 20 and 22 on Kerry Park at 3 frames.
Adding seeds until the flagged set stops changing would not stop where it
matters, so the count is fixed at three by default; the seeds are a list, so a
caller can pass more.

## The runs' placement noise level

The consensus of seeds 0, 1 and 2 on the four test-data captures, from the
starts of [image-subset-adjustment-measurements.md § The placement noise
level](image-subset-adjustment-measurements.md#the-placement-noise-level),
four per row. In each pair the first figure is with the runs' refined images
judged at the subset's σ and the second at the placement noise level, as the
code judges them. The columns are those of [The consensus](#the-consensus),
summed over the starts.

| Capture | Subset | Placed | Agreed | Flagged | Badly placed found, by the rotations | By the centres |
|---|---|---|---|---|---|---|
| seoul bull `_v02` | 3 | 31, 37 of 68 | 0, 0 | 31, 37 | 0 of 0, 9 of 9 | 0 of 0, 12 of 12 |
| seoul bull `_v02` | 6 | 63, 68 of 68 | 9, 21 | 54, 47 | 20 of 20, 17 of 17 | 34 of 37, 30 of 35 |
| seoul bull `_v02` | 10 | 68, 68 of 68 | 62, 65 | 6, 3 | 0 of 0, 0 of 0 | 0 of 0, 0 of 0 |
| seoul bull `_v02` | 16 | 68, 68 of 68 | 68, 68 | 0, 0 | 0 of 0, 0 of 0 | 0 of 0, 0 of 0 |
| dino | 3 | 257, 291 of 340 | 68, 96 | 189, 195 | 51 of 53, 71 of 71 | 52 of 54, 71 of 71 |
| dino | 6 | 285, 318 of 340 | 211, 252 | 74, 66 | 12 of 12, 11 of 11 | 13 of 13, 12 of 12 |
| dino | 10 | 339, 340 of 340 | 309, 328 | 30, 12 | 0 of 0, 0 of 0 | 0 of 0, 1 of 1 |
| dino | 16 | 340, 340 of 340 | 336, 338 | 4, 2 | 0 of 0, 0 of 0 | 0 of 0, 0 of 0 |
| seattle | 3 | 35, 82 of 104 | 0, 18 | 35, 64 | 0 of 0, 17 of 19 | 1 of 1, 43 of 50 |
| seattle | 6 | 101, 102 of 104 | 78, 81 | 23, 21 | 12 of 12, 13 of 13 | 13 of 13, 13 of 14 |
| seattle | 10 | 104, 104 of 104 | 94, 94 | 10, 10 | 1 of 1, 1 of 1 | 2 of 2, 2 of 2 |
| seattle | 16 | 104, 104 of 104 | 104, 104 | 0, 0 | 0 of 0, 0 of 0 | 0 of 0, 0 of 0 |
| Kerry Park `_v02` | 2 frames | 76, 149 of 192 | 8, 10 | 68, 139 | 23 of 25, 62 of 63 | 33 of 35, 77 of 78 |
| Kerry Park `_v02` | 3 frames | 153, 186 of 192 | 36, 91 | 117, 95 | 7 of 9, 3 of 3 | 8 of 10, 3 of 3 |
| Kerry Park `_v02` | 6 frames | 192, 192 of 192 | 192, 192 | 0, 0 | 0 of 0, 0 of 0 | 0 of 0, 0 of 0 |
| Kerry Park `_v02` | 10 frames | 192, 192 of 192 | 188, 188 | 4, 4 | 0 of 0, 0 of 0 | 0 of 0, 0 of 0 |

In all, the consensus gives a pose to 2,641 of the 2,816 images where it gave
one to 2,408, and the runs agree on 1,946 where they agreed on 1,763. The flag
finds 204 of 207 badly placed images in the rotation frame and 264 of 278 in
the centre frame, where it found 126 of 132 and 156 of 165: the badly placed
images added, all but one at the sizes where one run does not work, are nearly
all flagged. Of the images flagged, 695 where 645 were, about three in ten are
badly placed in the rotation frame and nearly four in ten in the centre frame.
The bound of 30 of the runs' σ is unchanged.
