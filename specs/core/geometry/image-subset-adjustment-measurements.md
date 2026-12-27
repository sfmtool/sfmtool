# Image Subset Adjustment Measurements

This file records the measurements behind
[image-subset-adjustment.md](image-subset-adjustment.md): how close one run of
`bundle_adjust_image_subset` comes to a full adjustment from the same start,
how its images end, and the work it does beside the full adjustment's. They
were taken when the function was built, the first half of step 8 of
[drafts/bundle-adjustment-scaling.md](../../drafts/bundle-adjustment-scaling.md#steps),
with a script that is not in the repository, but for [the spread
choice](#the-spread-choice), measured when that was added, on the four
test-data ground truths (the seoul bull's `_v02`, the dino's, seattle's and
Kerry Park's `_v02`), on the 333-image walking video that draft measures and on
an early solve of a 143-image capture. The walking video's file was written by
a development build whose colour model the reader does not accept, so it was
read from a copy whose colour model the reader accepts, and the early solve's
likewise from a copy with another version's colour model put in; neither the
run nor the adjuster reads the colour model.

## The setup

Each capture's **reference** is its stored state adjusted in full by
`bundle_adjust_in_passes` at its defaults. Each start perturbs the stored
poses with one of three seeds, each image's rotation by a random turn of
about 0.2° (a normal draw of 0.2°/√3 per axis) and its centre by about 0.5%
of the extent of the camera centres (the norm of their spans on the three
axes), with the points as stored. From each start ran:

- **full**: `bundle_adjust_in_passes` at its defaults over every observation;
- **runs**: `bundle_adjust_image_subset` at its defaults, with a random
  subset of each size from seeds 0, 1 and 2, so nine runs per size. On Kerry
  Park the size is in rig frames of two images.

The early solve is measured from its stored poses, which are the solve's
own, and from one perturbed start; its reference is the passes from its
stored poses.

The poses are compared with the reference's in the frame that best maps the
poses of the images the run left fitting (the subset's images the passes
class fitting and the others whose refinement ended `Fitting`): the rotation
that is the chordal mean of their rotation differences, then the scale and
offset that best map their centres, since the subset's adjustment fixes no
gauge and an image the run did not place would pull a frame fitted to every
image. *All images* are the images with an observation; *fitting* are the
images the run left fitting. *Inliers* are the observations within the
refinement's inlier bound, 5 σ at the subset's σ, at the end. *Worst over
1°* counts the runs whose worst image of all images, fitting or not, is more
than 1° off, so a run can count there while its worst fitting image is under
1°.

*Work* is counted as in
[image-pose-refinement-measurements.md](image-pose-refinement-measurements.md#the-setup):
Levenberg–Marquardt iterations and rows linearized, for the passes their
iterations times the observations each solve was over, and for the
refinement the sum over images of each image's iterations times the
observations in its last solve. An iteration of the passes also forms and
factors the reduced camera system over the images it solves, a subset's
only as wide as the subset, and a refinement's iteration a 6×6 system per
image. Wall-clock times are the best of three runs, of one on the walking
video and the early solve's perturbed start, on a machine heavily loaded by
other work, so they are a rough guide only.

The tables of "One run" were taken with the refined images judged fitting or
stuck at the subset's σ; [The placement noise level](#the-placement-noise-level)
measures the same captures with both that test and the one the code applies.
The subset's adjustment, the pose each other image reaches and the work do
not depend on which noise level judges them.

## The full adjustment

| Capture | Images, observations, reference σ | Full against the reference: rotation (median, worst), centre (median, worst) | Iterations, rows | Best wall clock |
|---|---|---|---|---|
| seoul bull `_v02` | 17, 1,220, 0.074 px | 0.020–0.028°, 0.049–0.068°; 0.010–0.016%, 0.035–0.050% | 20–29, 23–34 k | 0.049–0.073 s |
| dino | 85, 23,432, 0.091 px | 0.0015–0.0016°, 0.027–0.053°; 0.0006–0.0007%, 0.006–0.015% | 15–16, 349–373 k | 0.43–0.84 s |
| seattle | 26, 2,377, 0.045 px | 0.0055–0.0068°, 0.018–0.021°; 0.006–0.011%, 0.018–0.026% | 16, 37 k | 0.072–0.078 s |
| Kerry Park `_v02` | 48, 3,602, 0.116 px | 0.0076–0.0085°, 0.047–0.091°; 0.014–0.017%, 0.16–0.54% | 40–100, 132–326 k | 1.8–3.5 s |
| walking video | 333, 461,633, 0.122 px | 0.0007–0.0009°, 0.0049–0.0064°; 0.002–0.005%, 0.008–0.010% | 60–106, 26.5–45.7 M | 72–186 s |
| early solve, perturbed | 143, 16,334, 0.674 px | 0.41°, 13°; 0.11%, 1.8% | 180, 2.8 M | 72 s |

The full adjustment settled from every start. From the early solve's stored
poses it is the reference, 180 iterations and 2.6 M rows in 20 s; from its
perturbed start it did not come back, with 0.41° at the median image and 13°
at the worst. On the early solve each of the three passes' solves stopped at
its 60-iteration budget, the last with a step of 1.7° in its largest
rotation, and the passes settled on their decisions, so its reference is not
the minimum.

## One run

| Capture | Subset | Fitting images | All images: rotation (median, worst) | Fitting: worst rotation | Centre, median | Inliers | Worst over 1° | Subset's adjustment: iterations, rows | Refinement rows | Best wall clock |
|---|---|---|---|---|---|---|---|---|---|---|
| seoul bull | 3 | 2–8 of 17 | 0.087–1.7°, 0.42–6.1° | 0.087–6.1° | 0.22–3.1% | 3–50% | 6 of 9 | 13–71, 1–3 k | 0.2–5 k | 0.019–0.058 s |
| seoul bull | 6 | 6–13 | 0.12–8.2°, 0.86–11° | 0.58–11° | 0.08–3.3% | 23–67% | 7 of 9 | 18–311, 6–73 k | 4–6 k | 0.029–0.39 s |
| seoul bull | 10 | 13–17 | 0.067–0.27°, 0.19–1.1° | 0.19–1.1° | 0.03–0.86% | 54–90% | 1 of 9 | 22–135, 13–76 k | 4–7 k | 0.043–0.25 s |
| seoul bull | 16 | 17 | 0.015–0.042°, 0.036–0.094° | 0.036–0.094° | 0.008–0.019% | 95–96% | 0 of 9 | 20–30, 21–33 k | 1–2 k | 0.054–0.075 s |
| dino | 3 | 19–63 of 85 | 0.029–0.31°, 0.42–5.6° | 0.044–2.2° | 0.012–0.22% | 7–65% | 3 of 9 | 16–43, 4–15 k | 46–191 k | 0.077–0.22 s |
| dino | 6 | 9–68 | 0.015–0.64°, 0.15–26° | 0.040–0.17° | 0.006–0.67% | 12–77% | 3 of 9 | 15–29, 15–35 k | 186–393 k | 0.11–0.22 s |
| dino | 10 | 70–81 | 0.010–0.016°, 0.056–0.71° | 0.056–0.10° | 0.004–0.006% | 74–88% | 0 of 9 | 14–31, 38–68 k | 387–448 k | 0.11–0.20 s |
| dino | 16 | 83–84 | 0.0075–0.0091°, 0.059–0.12° | 0.059–0.079° | 0.003–0.004% | 92–94% | 0 of 9 | 16–17, 61–70 k | 387–460 k | 0.14–0.28 s |
| seattle | 3 | 3–9 of 26 | 0.037–0.85°, 0.35–7.2° | 0.014–1.7° | 0.09–5.0% | 3–57% | 8 of 9 | 14–48, 0.7–9 k | 4–24 k | 0.018–0.048 s |
| seattle | 6 | 13–23 | 0.019–0.17°, 0.14–1.2° | 0.059–0.73° | 0.03–0.5% | 32–80% | 1 of 9 | 15–63, 4–12 k | 13–26 k | 0.037–0.073 s |
| seattle | 10 | 20–26 | 0.012–0.036°, 0.063–0.51° | 0.030–0.13° | 0.017–0.045% | 85–90% | 0 of 9 | 18–28, 13–27 k | 18–26 k | 0.040–0.070 s |
| seattle | 16 | 26 | 0.0086–0.025°, 0.025–0.087° | 0.025–0.087° | 0.010–0.021% | 92–96% | 0 of 9 | 17–23, 18–35 k | 15–19 k | 0.053–0.087 s |
| Kerry Park | 2 frames (4 images) | 6–16 of 48 | 0.14–0.85°, 1.5–144° | 0.12–0.58° | 0.64–12% | 7–24% | 9 of 9 | 48–360, 6–35 k | 13–34 k | 0.34–6.1 s |
| Kerry Park | 3 frames (6) | 6–34 | 0.049–0.44°, 0.24–99° | 0.21–0.48° | 0.2–8.4% | 7–51% | 5 of 9 | 34–218, 9–58 k | 17–28 k | 0.15–6.7 s |
| Kerry Park | 6 frames (12) | 45–48 | 0.036–0.053°, 0.17–2.9° | 0.16–0.40° | 0.06–0.16% | 72–81% | 1 of 9 | 36–341, 26–222 k | 35–39 k | 0.18–16 s |
| Kerry Park | 10 frames (20) | 45–48 | 0.019–0.037°, 0.30–8.9° | 0.10–0.33° | 0.04–0.09% | 87–90% | 4 of 9 | 34–355, 43–473 k | 33–41 k | 0.84–15 s |
| walking video | 6 | 261–333 of 333 | 0.011–0.062°, 0.11–0.43° | 0.044–0.31° | 0.04–0.2% | 53–69% | 0 of 9 | 20–91, 90–281 k | 2.2–3.6 M | 1.8–35 s |
| walking video | 33 | 333 | 0.0019–0.0068°, 0.016–0.030° | 0.016–0.030° | 0.007–0.015% | 87–88% | 0 of 9 | 38–104, 1.5–4.0 M | 7.6–8.2 M | 3.2–53 s |
| early solve, stored | 8 | 2–10 of 143 | 0.22–2.3°, 8.2–29° | 2.6–12° | 0.11–1.0% | 19–66% | 3 of 3 | 73–180, 2–69 k | 0.5–6 k | 0.35–2.4 s |
| early solve, stored | 16 | 13–26 | 0.68–0.97°, 12–31° | 4.6–12° | 0.47–0.75% | 55–60% | 3 of 3 | 80–180, 44–131 k | 12–17 k | 1.4–2.3 s |
| early solve, stored | 33 | 29–39 | 0.30–0.83°, 8.1–11° | 4.7–8.9° | 0.26–0.34% | 40–48% | 3 of 3 | 151–240, 293–530 k | 26–46 k | 2.8–4.1 s |
| early solve, perturbed | 8 | 3–11 | 2.6–4.7°, 8.7–26° | 7.7–26° | 1.9–4.4% | 1–6% | 3 of 3 | 67–119, 2–73 k | 1–9 k | 0.18–0.76 s |
| early solve, perturbed | 16 | 13–20 | 1.3–1.7°, 13–39° | 8.2–26° | 0.9–2.9% | 7–11% | 3 of 3 | 86–240, 45–144 k | 16 k | 0.64–2.3 s |
| early solve, perturbed | 33 | 29–39 | 0.46–1.4°, 8.0–22° | 4.6–17° | 0.68–0.83% | 15–30% | 3 of 3 | 126–300, 291–589 k | 36–61 k | 4.1–8.3 s |

Every run ended `Placed`: none of the subsets failed to be adjusted.

**How the images end.** The images outside the subset that the refinement
could not place are reported, and they are where the large errors are. On
the dino at 6 images the worst image is 26° off, but the worst fitting image
is 0.17° off; on Kerry Park at 10 frames the worst is 8.9° and the worst
fitting 0.33°. Over the nine runs at each size, the images outside the
subset ended:

| Capture | Subset | Fitting | Stuck | Unconstrained | Not converged | Points adjusted, triangulated, kept | The subset's σ (reference) |
|---|---|---|---|---|---|---|---|
| seoul bull | 6 | 0–7 of 11 | 2–11 | 0–2 | 0 | 100–136, 7–105, 47–133 | 0.018–0.061 px (0.074) |
| seoul bull | 10 | 3–7 of 7 | 0–4 | 0 | 0 | 163–232, 42–85, 0–27 | 0.040–0.064 px |
| dino | 6 | 6–63 of 79 | 14–66 | 0–7 | 0 | 311–515, 313–766, 18–619 | 0.030–0.056 px (0.091) |
| dino | 10 | 60–71 of 75 | 4–15 | 0–3 | 0 | 594–710, 518–638, 1–17 | 0.057–0.066 px |
| seattle | 6 | 7–17 of 20 | 0–13 | 0–4 | 0 | 79–182, 71–195, 3–72 | 0.015–0.031 px (0.045) |
| seattle | 10 | 11–16 of 16 | 0–3 | 0–2 | 0 | 175–230, 24–106, 0–28 | 0.034–0.038 px |
| Kerry Park | 2 frames | 2–12 of 44 | 25–42 | 0–7 | 0–2 | 39–134, 52–189, 159–261 | 0.024–0.034 px (0.116) |
| Kerry Park | 6 frames | 33–36 of 36 | 0–3 | 0 | 0 | 195–246, 141–192, 0–1 | 0.066–0.096 px |
| walking video | 6 | 255–327 of 327 | 0–69 | 0–16 | 0 | 1,161–1,921, 14,794–16,387, 0–1,950 | 0.052–0.072 px (0.122) |
| walking video | 33 | 300 of 300 | 0 | 0 | 0 | 8,027–9,653, 8,535–10,161, 0 | 0.093–0.096 px |
| early solve, stored | 8 | 0–5 of 135 | 1–11 | 120–134 | 0 | 12–397, 3–168, 4,732–5,191 | 0.081–0.52 px (0.674) |
| early solve, stored | 33 | 10–16 of 110 | 12–27 | 67–86 | 0 | 766–1,067, 830–1,021, 3,118–3,610 | 0.31–0.34 px |

**The subset's σ is smaller than the capture's.** A subset's points are
fitted to fewer observations each, two or three where the full adjustment
has more, so its residuals are smaller than the noise of the observations,
by up to a factor of six at the smallest subsets (0.0077 px against 0.045 on
seattle at 3 images, 0.024 against 0.116 on Kerry Park at 2 frames), and closer to it as the
subset grows (0.072–0.075 px against 0.074 on the seoul bull at 16). The
refinement reads that σ, so at small subsets an inlier bound in its units is
tight, and a stuck test read at it fails some images whose poses are near: on
the seoul bull at 6 images, from the Rust tests' three starts, refined again at three times the
subset's σ, 7 to 11 of the 11 images ended fitting where 0 to 7 had, with
the median image's rotation about the same. The run reads the subset's σ, as
the refinement's own measurements require of the σ at which its points were
placed; the passes over every image, run from its result, measure σ again
over every observation.

**Where one run works.** On the walking video one run at 33 images places
every image within 0.03° and 0.041% of the extent of the reference, the
median within 0.0019° to 0.0068°, as the draft's runs did, and at 6 images
it places 261 to 333 of the 333 images, the worst of them within 0.31°. On
the four test-data captures one run places every
image the report calls fitting near the reference once the subset is large
enough: at 10 images on the dino and seattle, 16 on the seoul bull and 6
frames on Kerry Park, the median image is within 0.010° to 0.053° of the
reference against a start 0.15° to 0.2° off, and the worst fitting image
within 0.030° to 0.40°. Below that, single runs break, as the draft found:
the seoul bull's 17 images seen by 275 points leave a subset of 6 images
loosely held, and the images the report calls fitting end up to 11° off. The full adjustment from the same
start reaches 0.0015° to 0.028° at the median, closer than every run but
three of the nine on the seoul bull at 16 images, whose medians of 0.015° to
0.017° are under the full adjustment's 0.020° to 0.021° from their starts.

**The early solve.** On an early solve of a 143-image capture, with 7 posed
images that have no observations and about 30 with fewer than 10, one run
does not place the capture, from its own poses or from a perturbed start, at
any size measured: the subset's points are seen by too few of the other
images, so 63 to 134 of them have fewer than 6 observations of the adjusted
points, are reported `Unconstrained` and keep their poses, and 2,800 to
5,200 of its 5,206 points are seen by too few posed images to be
triangulated and are kept. Of its own subset 3 to 16 images are classed
unconstrained by the passes. The median image is 0.22° to 2.3° off from its
own poses, against 0.12° for the stored solve itself, and the inliers are 19%
to 66% of the observations. The report says so in each of those counts, and
no run failed: the run is not the tool for an early solve, and a caller can
tell from its report that it did not place the capture.

**The work.** The subset's adjustment linearizes a share of what the full
adjustment does on the four test-data captures at the sizes that work: 38 to
68 thousand rows against 349 to 373 thousand on the dino at 10 images, 13 to
27 against 37 thousand on seattle. The refinement then linearizes about as
many rows as the full adjustment on the dino (387 to 448 thousand), each
through a 6×6 system rather than the reduced camera system, so a run takes
0.11 to 0.20 s against 0.43 to 0.84 s for the full adjustment there. On
the seoul bull and seattle, captures of 17 and 26 images, a run takes about
as long as the full adjustment. On Kerry Park the subset's adjustment from
some subsets runs 341 to 355 iterations and 222 to 473 thousand rows, more
than the full adjustment's 40 to 100 iterations, and a run takes up to 16 s
against 1.8 to 3.5 s. On the walking video a run at 33 images linearizes
9.1 to 12 million rows, 1.5 to 4.0 million in the subset's adjustment and 7.6
to 8.2 million in the refinement, against 26.5 to 45.7 million for the full
adjustment from the same start, whose 60 to 106 iterations are each over
every image; at 6 images, 2.3 to 3.9 million. Its wall clock, 3.2 to 53 s
against 72 to 186 s, was taken while builds of other work ran, so only the
counts compare.

## The placement noise level

The four test-data captures, with the reference, the subset sizes and the
size of the perturbations of [the setup](#the-setup), from three perturbed
starts of another random draw and from the stored poses, seeds 0, 1 and 2: twelve runs
per row. In each pair the first figure is with the images outside the subset
judged at the subset's σ and the second at the [placement noise
level](image-subset-adjustment.md#the-placement-noise-level) σ′, as the code
judges them. *Fitting* is summed over the runs and counts the subset's own
images too. *Badly placed* are the fitting images further than 40 of the
reference's σ from the reference, by the error of
[image-subset-consensus-measurements.md](image-subset-consensus-measurements.md#the-setup),
in the frame that best maps the run's fitting images. *Kept* are the points no step placed.

| Capture | Subset | The subset's σ (reference) | σ′ | Fitting | Badly placed | Kept points |
|---|---|---|---|---|---|---|
| seoul bull `_v02` | 3 | 0.016–0.059 px (0.074) | 0.039–0.114 px | 53, 76 of 204 | 14, 22 | 2312, 1948 |
| seoul bull `_v02` | 6 | 0.017–0.061 px (0.074) | 0.043–0.094 px | 102, 165 of 204 | 41, 79 | 1169, 346 |
| seoul bull `_v02` | 10 | 0.044–0.063 px (0.074) | 0.074–0.098 px | 200, 203 of 204 | 4, 4 | 11, 2 |
| seoul bull `_v02` | 16 | 0.070–0.076 px (0.074) | 0.089–0.097 px | 204, 204 of 204 | 0, 0 | 0, 0 |
| dino | 3 | 0.024–0.062 px (0.091) | 0.058–0.153 px | 416, 639 of 1020 | 102, 222 | 5138, 2464 |
| dino | 6 | 0.035–0.056 px (0.091) | 0.066–0.095 px | 659, 858 of 1020 | 41, 92 | 1651, 373 |
| dino | 10 | 0.050–0.066 px (0.091) | 0.071–0.088 px | 916, 981 of 1020 | 5, 7 | 136, 15 |
| dino | 16 | 0.068–0.079 px (0.091) | 0.085–0.096 px | 1000, 1009 of 1020 | 5, 5 | 4, 2 |
| seattle | 3 | 0.006–0.024 px (0.045) | 0.014–0.044 px | 66, 136 of 312 | 10, 53 | 2083, 1402 |
| seattle | 6 | 0.012–0.031 px (0.045) | 0.029–0.049 px | 236, 264 of 312 | 16, 20 | 395, 189 |
| seattle | 10 | 0.029–0.037 px (0.045) | 0.040–0.048 px | 282, 284 of 312 | 1, 1 | 129, 127 |
| seattle | 16 | 0.035–0.042 px (0.045) | 0.044–0.051 px | 311, 311 of 312 | 0, 0 | 0, 0 |
| Kerry Park `_v02` | 2 frames | 0.005–0.095 px (0.116) | 0.013–0.152 px | 115, 232 of 576 | 36, 99 | 2617, 1508 |
| Kerry Park `_v02` | 3 frames | 0.017–0.052 px (0.116) | 0.034–0.088 px | 220, 332 of 576 | 11, 11 | 1798, 1260 |
| Kerry Park `_v02` | 6 frames | 0.067–0.093 px (0.116) | 0.093–0.129 px | 567, 570 of 576 | 0, 0 | 11, 7 |
| Kerry Park `_v02` | 10 frames | 0.093–0.111 px (0.116) | 0.116–0.135 px | 560, 560 of 576 | 0, 0 | 5, 5 |

Every image fitting at σ is fitting at σ′. At the sizes where one run works,
10 and 16 images and 6 and 10 frames, 4,040 images fit at σ and 4,122 of
4,224 at σ′, and the badly placed among them go from 15 to 17. Most of the gain
is on the dino at 10 images, where 65 of the 104 images that did not fit do.
Below those sizes 1,867 images fit at σ and 2,702 at σ′, and the badly
placed go from 271 to 598: the subset itself is loosely held there, so its
points are off by more than the noise and so are the images placed against
them, by either test.

**One case.** From the dino's stored poses, the random subset of 10 images of
seed 1 ends at σ = 0.050 px against the capture's 0.091 px, with 19% of its
residuals from points two of its images see. At σ, 24 of the 75 images outside
it are stuck, though all started at their right poses. At σ′ = 0.071 px, 18 of
those 24 are fitting, the worst of them 0.06° from its place, and 6 stay
stuck.

**The correction.** Over the 26 runs in which more than 95% of the residuals
are of points seen twice, the subset's σ is 0.31 of the reference's at the
median and σ′ 0.76. With the root mean square factor √(1 − 3/(2k)) at every
`k`, one half in place of 0.405 for a position seen twice, it is 0.62. Over
all 192 runs that factor would admit 769 of the images stuck at σ, 233 of
them badly placed, and σ′ admits 904, 300 of them badly placed; these counts
leave out the runs with too few images fitting at σ to fit a frame to. At 16
images and 10 frames σ′ is up to 1.3 times the reference's σ, which is itself
the uncorrected median over every track of the capture.

### The evidence an image is placed from

Of the images σ′ admits, those with few observations of adjusted points are
badly placed more often than those with many. Three measures of the evidence
an image is judged from were compared as a bound under which an image would
not be placed, over the 904 images σ′ admits and the 4,161 fitting at σ, in
runs with three or more images fitting at σ. *Predicted displacement* is the
image's displacement expected from its pose's covariance, that of its
inliers' normal equations at σ′, in units of the reference's σ.

| Measure, and the bound refused | Admitted by σ′: badly placed refused, of 300 | others refused, of 604 | Fitting at σ: badly placed refused, of 159 | others refused, of 4,002 |
|---|---|---|---|---|
| observations of adjusted points, under 12 | 41 | 14 | 40 | 33 |
| the same, under 30 | 146 | 112 | 94 | 312 |
| the same, under 50 | 219 | 263 | 117 | 645 |
| their share of the image's observations, under 0.1 | 50 | 7 | 48 | 37 |
| the same, under 0.2 | 113 | 35 | 73 | 153 |
| the same, under 0.3 | 150 | 78 | 111 | 298 |
| predicted displacement, over 5 | 180 | 98 | 122 | 405 |
| the same, over 8 | 144 | 36 | 108 | 238 |
| the same, over 10 | 122 | 19 | 92 | 163 |

A count does not carry over between captures: 50 observations are few on the
dino, whose images have a median of 247 in all, and most of what an image of
the seoul bull has, a median of 68. No measure refuses half of the
badly placed images without refusing 6% or more of the others, and where the
bound would lie is read from these captures alone, so the adjustment applies
none beyond `min_observations`.

## The spread choice

A subset of [the spread choice](image-subset-adjustment.md#the-spread-choice)
beside a random one, on the four test-data captures, with the reference, the
sizes and the size of the perturbations of [the setup](#the-setup), from twelve
perturbed starts of another random draw. The random subset is of seeds 0, 1 and
2, so 36 runs per row. The spread one is the same for every seed up to
saturation, so 12 runs, and 36 with those seeds past it. Each figure is the
mean over the starts of the mean over the seeds, the random subset's first and
the spread one's second. *Badly placed* are the fitting images further than 40
of the reference's σ from the reference, as in [The placement noise
level](#the-placement-noise-level). *Median rotation* is the median, over the
runs that ended `Placed`, of the rotation error of the run's median image.

| Capture | Subset | Fitting | Stuck | Badly placed | Median rotation | Kept points |
|---|---|---|---|---|---|---|
| seoul bull `_v02` | 3 | 6.8, 4.8 of 17 | 1.1, 0.0 | 2.1, 0.7 | 0.24°, 0.26° | 156, 224 |
| seoul bull `_v02` | 6 | 13.3, 12.2 of 17 | 2.6, 4.2 | 8.4, 10.8 | 0.46°, 3.6° | 30, 50 |
| seoul bull `_v02` | 10 | 16.5, 15.9 of 17 | 0.5, 1.0 | 2.6, 3.9 | 0.13°, 0.16° | 3, 5 |
| seoul bull `_v02` | 16 | 17.0, 17.0 of 17 | 0.0, 0.0 | 0.0, 0.0 | 0.024°, 0.029° | 0, 0 |
| dino | 3 | 53.6, 70.8 of 85 | 19.0, 10.1 | 22.0, 1.8 | 0.065°, 0.02° | 175, 20 |
| dino | 6 | 72.9, 81.5 of 85 | 9.6, 3.5 | 5.6, 2.0 | 0.017°, 0.011° | 27, 2 |
| dino | 10 | 82.3, 83.6 of 85 | 1.7, 1.4 | 0.6, 0.8 | 0.012°, 0.0071° | 1, 0 |
| dino | 16 | 84.3, 84.8 of 85 | 0.7, 0.2 | 0.6, 0.0 | 0.0082°, 0.005° | 0, 0 |
| seattle | 3 | 11.7, 14.5 of 26 | 7.2, 5.8 | 4.3, 2.6 | 0.19°, 0.059° | 113, 44 |
| seattle | 6 | 22.1, 24.5 of 26 | 1.5, 1.0 | 2.7, 3.8 | 0.034°, 0.064° | 17, 4 |
| seattle | 10 | 23.9, 25.9 of 26 | 0.8, 0.0 | 0.1, 2.5 | 0.023°, 0.025° | 10, 0 |
| seattle | 16 | 25.9, 26.0 of 26 | 0.1, 0.0 | 0.0, 0.6 | 0.012°, 0.017° | 0, 0 |
| Kerry Park `_v02` | 2 frames | 20.6, 22.4 of 48 | 26.8, 24.5 | 6.9, 3.2 | 0.31°, 0.16° | 120, 74 |
| Kerry Park `_v02` | 3 frames | 27.3, 46.0 of 48 | 20.7, 2.0 | 1.6, 1.3 | 0.15°, 0.068° | 101, 3 |
| Kerry Park `_v02` | 6 frames | 47.4, 46.2 of 48 | 0.6, 1.8 | 0.0, 0.0 | 0.044°, 0.037° | 1, 3 |
| Kerry Park `_v02` | 10 frames | 46.4, 47.2 of 48 | 1.6, 0.8 | 0.0, 0.0 | 0.024°, 0.03° | 1, 1 |

**Where it helps.** On the dino a spread subset of 3 images leaves 1.8 fitting
images badly placed where a random one leaves 22.0, with 71 images fitting
against 54, and at 6 images 2.0 against 5.6; at 10 images the two leave about
as many, 0.8 and 0.6. Its median image is closer at every size. On Kerry Park a
spread subset of 3 frames places 46 of the 48 images against 27, and at 2
frames fewer of the fitting images are badly placed. At 6 and 10 frames
neither kind leaves a badly placed fitting image, and the two are alike.

**Where it does not.** On seattle more of the fitting images are badly placed
with a spread subset at 6, 10 and 16 images: at 10, 2.5 per run in all twelve
runs, against two images in 1 of 36 runs of a random one. The capture's last
eight images have 27 to 42 observations each, where its first seven have over
150. The spread subset takes images 21 and 25 from every start, among its first
six. At 10 images the random subset leaves images 24 and 25 stuck or
unconstrained in 24 of its 36 runs, where the spread one leaves both fitting in
all 12 runs but one, 38 to 146 of the reference's σ off. On the seoul bull at 6
and 10 images a spread subset is also worse, its median image 3.6° off at 6
against 0.46°, and at 3 images 7 of its 12 runs end `Degenerate`, where no
random run did: the three images of each of those 7, which look at different
parts from different sides, share 3 points. Every other spread run of the table
ended `Placed`. At 16 images of 17 the two are the same but for the image left
out.

**Saturation.** The seoul bull saturates at 11 to 13 of its 17 images, the dino
at 71 to 76 of 85, seattle at 11 to 14 of 26 and Kerry Park at 22 or 23 of its
24 frames, over these starts; from the stored poses, 12, 75, 12 and 22. Only
the seoul bull's and seattle's rows at 16 images are past it. Captures of tens
of images do not say how a spread subset compares at the sizes of a large one.
The 12,310-image video capture of
[image-subset-adjustment.md](image-subset-adjustment.md#the-spread-choice)
saturates at 3% to 4% of its images, measured with a prototype of the method.

**The cost.** On the dino, the largest of the four with 23,432 observations,
choosing every image takes 1.4 to 1.8 ms, the best of seven calls from each
start, and computes 509 to 548 gains, where a scan of every image at each step
would compute about 3,600. On a synthetic scene of 12,310 images and 13.0
million observations of 1.5 million points it takes 0.45 s, the best of three,
through the Python binding, and computes 82,435 gains to saturation at 855
images, where a scan would compute about 10 million.
