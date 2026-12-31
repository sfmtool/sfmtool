# Image Subset Adjustment Measurements

This file records the measurements behind
[image-subset-adjustment.md](image-subset-adjustment.md): how close one run of
`bundle_adjust_image_subset` comes to a full adjustment from the same start,
how its images end, and the work it does beside the full adjustment's. They
were taken when the function was built, the first half of step 8 of
[drafts/bundle-adjustment-scaling.md](../../drafts/bundle-adjustment-scaling.md#steps),
with a script that is not in the repository, but for [the spread
choice](#the-spread-choice) and [the carried poses](#the-carried-poses), each
measured when it was added, on the four
test-data ground truths (the seoul bull's `_v02`, the dino's, seattle's and
Kerry Park's `_v02`), on the 333-image walking video that draft measures and on
an early solve of a 143-image capture. The walking video's file was written by
a development build whose colour model the reader does not accept, so it was
read from a copy whose colour model the reader accepts, and the early solve's
likewise from a copy with another version's colour model put in; neither the
run nor the adjuster reads the colour model.

The tables before § [The carried poses](#the-carried-poses) were taken when an
image the refinement could not fit was left at the pose the refinement reached,
or at the one given, and was not refined again, so their figures over all images
and their counts of fitting images are of that rule.

Every table was taken when the refinement's step turned the camera about the
world origin, with its translation held. It now turns the camera
[about its own centre](absolute-pose.md#the-step-of-a-pose), so the
refinement's rows differ from the ones below, and so can the pose it reaches
for an image that starts far from its minimum.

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
points and are reported `Unconstrained`, and 2,800 to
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
2, so 36 runs per row; the spread one has no seed, so 12. Each figure is the
mean over the runs, the random subset's first and the spread one's second.
*Badly placed* are the fitting images further than 40 of the reference's σ from
the reference, as in [The placement noise level](#the-placement-noise-level).
*Median rotation* is the median, over the runs, of the rotation error of the
run's median image. *Shared points* are those two or more images of the subset
see, and *parts* the groups its images, or frames, fall into when two of them
are joined by 20 shared points or more. Every run of the table ended `Placed`.

| Capture | Subset | Fitting | Stuck | Unconstrained | Badly placed | Median rotation | Kept points | Shared points | Parts |
|---|---|---|---|---|---|---|---|---|---|
| seoul bull `_v02` | 3 | 6.8, 8.0 of 17 | 1.1, 0.0 | 8.7, 9.0 | 2.06, 0.75 | 0.24°, 0.17° | 156, 125 | 54, 96 | 1.7, 1.0 |
| seoul bull `_v02` | 6 | 13.3, 12.1 of 17 | 2.6, 0.1 | 1.1, 4.8 | 8.36, 0.92 | 0.46°, 0.15° | 30, 64 | 140, 148 | 2.3, 1.0 |
| seoul bull `_v02` | 10 | 16.5, 16.5 of 17 | 0.5, 0.4 | 0.0, 0.0 | 2.56, 1.50 | 0.13°, 0.12° | 3, 3 | 218, 233 | 1.3, 1.0 |
| seoul bull `_v02` | 16 | 17.0, 17.0 of 17 | 0.0, 0.0 | 0.0, 0.0 | 0.00, 0.00 | 0.024°, 0.022° | 0, 0 | 275, 275 | 1.0, 1.0 |
| dino | 3 | 53.6, 76.6 of 85 | 19.0, 4.4 | 12.3, 4.0 | 21.97, 4.67 | 0.065°, 0.015° | 175, 6 | 207, 502 | 1.0, 1.0 |
| dino | 6 | 72.9, 79.5 of 85 | 9.6, 1.5 | 2.1, 4.0 | 5.61, 1.33 | 0.017°, 0.012° | 27, 1 | 498, 652 | 1.3, 1.0 |
| dino | 10 | 82.3, 83.2 of 85 | 1.7, 1.8 | 1.0, 0.0 | 0.58, 0.67 | 0.012°, 0.0066° | 1, 1 | 650, 973 | 1.0, 1.0 |
| dino | 16 | 84.3, 84.3 of 85 | 0.7, 0.7 | 0.0, 0.0 | 0.56, 0.08 | 0.0082°, 0.0057° | 0, 0 | 775, 1110 | 1.0, 1.0 |
| seattle | 3 | 11.7, 13.6 of 26 | 7.2, 7.4 | 7.0, 5.0 | 4.25, 0.00 | 0.19°, 0.057° | 113, 48 | 85, 184 | 1.7, 1.0 |
| seattle | 6 | 22.1, 20.2 of 26 | 1.5, 1.5 | 2.4, 4.2 | 2.67, 0.42 | 0.034°, 0.024° | 17, 28 | 137, 210 | 2.0, 1.0 |
| seattle | 10 | 23.9, 21.8 of 26 | 0.8, 1.2 | 1.0, 3.0 | 0.06, 0.00 | 0.023°, 0.011° | 10, 26 | 200, 238 | 2.3, 1.0 |
| seattle | 16 | 25.9, 22.5 of 26 | 0.1, 1.0 | 0.0, 2.5 | 0.03, 0.00 | 0.012°, 0.0069° | 0, 21 | 248, 250 | 2.7, 1.0 |
| Kerry Park `_v02` | 2 frames | 20.6, 25.3 of 48 | 26.8, 21.5 | 0.6, 1.2 | 6.86, 6.17 | 0.31°, 0.19° | 120, 69 | 96, 135 | 1.0, 1.0 |
| Kerry Park `_v02` | 3 frames | 27.3, 44.8 of 48 | 20.7, 3.2 | 0.0, 0.1 | 1.61, 0.08 | 0.15°, 0.09° | 101, 5 | 132, 169 | 1.0, 1.0 |
| Kerry Park `_v02` | 6 frames | 47.4, 47.2 of 48 | 0.6, 0.8 | 0.0, 0.0 | 0.00, 0.00 | 0.044°, 0.038° | 1, 1 | 231, 253 | 1.0, 1.0 |
| Kerry Park `_v02` | 10 frames | 46.4, 47.2 of 48 | 1.6, 0.8 | 0.0, 0.0 | 0.00, 0.08 | 0.024°, 0.027° | 1, 3 | 301, 326 | 1.0, 1.0 |

**Badly placed images.** A spread subset leaves fewer than a random one at 12 of
the 16 sizes and as many at two, where neither leaves any. At the other two it
leaves 0.08 of an image per run more. On the dino at 10 images those are image
68 in 7 of 12 runs and image 84 in one, 43 to 51 of the reference's σ off where
the bound is 40; with a random subset fewer runs have one, and the worst is 395
σ off. On Kerry Park at 10 frames it is one image in one of 12 runs, 42 σ off.
The median image is closer with a spread subset in every row but that one.

**Images it leaves unplaced.** On the seoul bull at 6 images and on seattle at
6, 10 and 16, fewer images are fitting with a spread subset, and more are
unconstrained. They are the images that share few points with the rest: on
seattle its last eight, with 27 to 42 observations each where the first seven
have over 150. A random subset of 16 of the 26 images holds about five of them
and a spread one one or two. The spread choice takes images with larger links
first, so those images then see too few adjusted points to be placed. On Kerry
Park at 6 frames the difference is 0.2 of an image, and it is in the stuck ones.

**Shared points and parts.** At the small sizes a random subset in several
parts leaves more badly placed images than one in a single part: 3.1 against
0.0 per run on the seoul bull at 3 images, 10.0 against 5.2 at 6, and 3.9
against 0.2 on seattle at 6. It is not so at every size: a random subset of 10
images of seattle was never in one part and left 0.06 per run. Every spread
subset of the table is in one part, and none of its units is weakly linked.
Choosing every unit, from the stored poses, gives none that is weakly linked on
the seoul bull, the dino and Kerry Park and three on seattle, the first of them
the 22nd of its 26 images.

### The link and the gains

The same 12 starts and 16 sizes with other values of the link a unit needs, the
gains as they are, measured with a prototype whose row at 48 is the table
above. *Badly placed* is the sum over the 16 rows of the mean per
run, 57.2 for a random subset. *Worse than random* lists the rows with more than
the random subset by over 0.05.

| Link needed | Badly placed | Worse than random |
|---|---|---|
| 1 | 35.3 | seoul bull 6 and 10, dino 10, seattle 10, Kerry Park 10 |
| 12 | 31.3 | seoul bull 10, dino 10, seattle 10, Kerry Park 10 |
| 24 | 23.5 | dino 10, seattle 10, Kerry Park 10 |
| 36 | 17.7 | dino 10, seattle 10, Kerry Park 10 |
| 48 | 16.7 | dino 10, Kerry Park 10 |
| 60 | 26.7 | seoul bull 10, dino 10, Kerry Park 10 |
| 96 | 26.3 | seoul bull 10, dino 10, Kerry Park 10 |

The link changes the seoul bull and seattle, whose images share few points, and
hardly the other two. A smaller one leaves badly placed images on seattle at 10
images: 2.3 per run at 1 and 12, 1.8 at 24, 1.1 at 36 and none at 48. It also
leaves more images fitting there, 25.8 against 21.8. A larger one is worse on
the seoul bull at 10 images, 12.3 per run at 60 and 96 against 1.5 at 48:
before the tenth image no unit left has so large a link, and the rule for a
weakly linked unit then takes the neighbours of those already chosen, images 0
to 9 of the 17 from every start. 48 is the value derived from the solve's
defaults; the rows of these two small captures change on both sides of it.

With the link at 48, eight sets of weights, a first view worth 1/2,
3/4 or 1 of a second, a view from the same direction 1/10, 1/4 or 1/2 of
another, and a fall of 2/`v` or 4/`v²` past the third view, sum to between 15.9
and 20.3, and every one of them is worse than random at one or both of the dino
at 10 images, by up to 0.34 of an image per run, and Kerry Park at 10 frames, by
0.08. Differences of that size between the weights are not evidence for one of
them.

### A 12,310-image capture

One run of each kind on a 12,310-image video capture, with a slow drift added to
its poses, from the same start with a median rotation error of 1.41°. The subset
of 1,000 images is adjusted by one plain solve of 160 iterations with a loss
scale of 20 px, and then `bundle_adjust_image_subset` runs with the same images
and three passes of 20 iterations. The errors are of all 12,310 images, against
the poses before the drift was added.

| Subset of 1,000 | Rotation: median, 90%, 99% | Observations within 2 px | Other images fitting, stuck, unconstrained | Points two of its images see |
|---|---|---|---|---|
| random, seed 0 | 0.28°, 1.48°, 8.2° | 83.3% | 11,058, 238, 1 | 229,684 |
| random, seed 1 | 0.24°, 0.99°, 4.7° | 83.6% | 11,081, 199, 27 | 219,737 |
| spread | 0.30°, 1.25°, 5.8° | 81.7% | 10,667, 415, 226 | 341,490 |

The spread subset is no better than a random one here at the median, though its
images share half as many points again. 305 of the images outside it have under
20 observations of the points it placed, against 18 and 72 for the random
subsets, and 40 of the 305 are fitting: the choice takes images with many shared
points and leaves some of the parts few images see without any. Two of the
12,310 units are weakly linked when every one is chosen, the first after 12,307
others, so the link does not mark those parts.

### The cost

Choosing every unit takes 0.8 ms on the seoul bull, 1.0 ms on seattle and Kerry
Park and 3.4 ms on the dino, the largest of the four with 23,432 observations,
where the steps change about 127,000 terms of the gains and 46,864 of the
links, the observations twice over. On a synthetic scene of 12,310 images and
13.0 million observations of 1.5 million points, the best of three calls
through the Python binding, on a machine loaded by other work:

| Units chosen | Time | Gain terms changed | Link terms changed |
|---|---|---|---|
| 300 | 0.89 s | 8.3 million | 1.2 million |
| 1,000 | 0.84 s | 26.6 million | 2.5 million |
| 2,000 | 0.97 s | 51.9 million | 4.5 million |
| 12,310 | 1.91 s | 322.7 million | 26.1 million |

At the sizes a subset has, most of the time is the pass over the observations
that finds what each unit sees and the points it shares, which does not depend
on the size.

## The carried poses

What an image that the run cannot refine should be given
([image-subset-adjustment.md § The carried
poses](image-subset-adjustment.md#the-carried-poses)), measured on the four
test-data captures and on the 12,310-image one. Three poses of each image are
compared: the one its *first refinement* left, or for an `Unconstrained` image
the pose given; the *carried* one; and the one the function *returns*, chosen
among the carried pose and the two refinements'. The poses of every other image
are the same in the three, bit for bit.

The starts are 0.2° and 0.5% of the extent off (*0.2°*), the same with 10% of
the keypoints moved to random pixels (*0.2°, 10% wrong*), the same with 3 images
turned by 20° and moved by 10% (*3 images 20°*), 2° and 2% off independently
(*2°*), 2° and 2% off by a smooth function of the image's place in the capture
(*drift*), each from three seeds with the points triangulated at the start's
poses, and the frozen solve file of each capture that has one, as it stands
(*solve file*). From each start ran subsets of 3, 6 and 10 images, or 2, 3 and 6
frames of Kerry Park, random from seeds 0, 1 and 2 and spread: 756 runs, of
which 750 left at least 3 images fitting, 2 of them in the subset. In these the
first refinement leaves 9,139 images not fitting, 6,244 of them stuck, 2,868
unconstrained and 27 not converged. Errors are against the ground truth in the
frame of the images the first refinement left fitting, a centre's in percent of
the extent.

| Images | Count | Pose | Within 1° | Within 5° | Rotation: median, 99%, worst | Centre: median, 99% |
|---|---|---|---|---|---|---|
| not fitting | 9,139 | first refinement | 5,348 | 8,341 | 0.58°, 31.7°, 165° | 1.29, 77 |
| | | carried | 5,122 | 8,888 | 0.48°, 20.0°, 23° | 0.98, 12 |
| | | **returned** | 6,214 | 8,839 | 0.31°, 20.0°, 23° | 0.75, 13 |
| stuck | 6,244 | first refinement | 3,733 | 5,595 | 0.53°, 40.3°, 165° | 1.23, 91 |
| | | carried | 3,461 | 6,069 | 0.44°, 20.0°, 21° | 1.01, 13 |
| | | **returned** | 4,550 | 6,020 | 0.25°, 20.0°, 21° | 0.62, 15 |
| unconstrained | 2,868 | given | 1,612 | 2,741 | 0.72°, 20.0°, 24° | 1.36, 21 |
| | | **carried, returned** | 1,650 | 2,801 | 0.60°, 20.0°, 23° | 0.93, 11 |
| not converged | 27 | first refinement | 3 | 5 | 44°, 122°, 123° | 99,000, 630,000 |
| | | carried | 11 | 18 | 2.6°, 20.1°, 20° | 1.60, 11 |
| | | **returned** | 14 | 18 | 0.65°, 20.1°, 20° | 0.88, 11 |
| all | 32,975 | first refinement | 28,478 | 32,058 | 0.06°, 19.2°, 165° | 0.05, 21 |
| | | carried | 28,252 | 32,605 | 0.06°, 5.5°, 62° | 0.06, 10 |
| | | **returned** | 29,344 | 32,556 | 0.06°, 6.1°, 62° | 0.04, 10 |

The images over 5° fall from 798 to 300, where carrying every image leaves 251,
and those within 1° rise by 1,092 over the carried poses and by 866 over the
first refinement's. The images still 20° off are those the start turned by 20°,
which no neighbour shares. The worst of all images, 62° off, is one whose
refinement ended fitting. The worst centre the first refinement left is 3·10⁹% of
the extent off. The observations within the inlier bound over all runs are
0.7% fewer than with the first refinement's poses, and 2.7% fewer with every
image carried: a refinement moves an image to fit what it can, wherever that is.

3,564 of the images are given their first refinement's pose, 5,234 the carried
one, 2,868 of them unconstrained, and 341 the second refinement's. 260 of the last come to
fit, 257 of them on the dino; they were 2.2° off at the median, 112° at the
worst, and are 0.03° and 3°.

By capture and by start, the images not fitting, first refinement → carried →
returned:

| | Count | Within 1° | Within 5° | Median rotation | 99% rotation | Median centre |
|---|---|---|---|---|---|---|
| seoul bull | 978 | 489 → 520 → 538 | 895 → 939 → 935 | 1.00° → 0.66° → 0.61° | 32° → 20° → 20° | 2.00 → 1.24 → 1.15 |
| dino | 3,822 | 1,849 → 1,805 → 2,281 | 3,456 → 3,701 → 3,662 | 1.11° → 1.12° → 0.39° | 51° → 20° → 20° | 0.96 → 0.95 → 0.57 |
| seattle | 1,562 | 1,082 → 998 → 1,102 | 1,425 → 1,495 → 1,495 | 0.30° → 0.31° → 0.29° | 43° → 20° → 20° | 0.87 → 1.01 → 0.74 |
| Kerry Park | 2,777 | 1,928 → 1,799 → 2,293 | 2,565 → 2,753 → 2,747 | 0.42° → 0.31° → 0.25° | 23° → 4.4° → 5.5° | 1.72 → 0.94 → 0.85 |
| 0.2° | 1,354 | 1,130 → 1,353 → 1,338 | 1,276 → 1,354 → 1,354 | 0.23° → 0.23° → 0.19° | 19° → 0.5° → 1.1° | 0.62 → 0.57 → 0.46 |
| 0.2°, 10% wrong | 1,845 | 1,512 → 1,839 → 1,805 | 1,710 → 1,845 → 1,844 | 0.26° → 0.23° → 0.20° | 29° → 0.6° → 1.4° | 0.64 → 0.59 → 0.47 |
| 3 images 20° | 1,571 | 1,102 → 1,332 → 1,317 | 1,323 → 1,364 → 1,362 | 0.32° → 0.23° → 0.22° | 51° → 20° → 20° | 1.12 → 0.71 → 0.68 |
| 2° | 1,701 | 616 → 153 → 759 | 1,591 → 1,700 → 1,690 | 1.64° → 2.07° → 1.28° | 78° → 4.4° → 4.8° | 2.67 → 2.52 → 2.00 |
| drift | 1,934 | 697 → 143 → 709 | 1,775 → 1,913 → 1,881 | 1.75° → 2.20° → 1.69° | 20° → 5.1° → 5.6° | 2.38 → 2.82 → 2.07 |
| solve file | 734 | 291 → 302 → 286 | 666 → 712 → 708 | 1.20° → 1.14° → 1.21° | 9.4° → 5.4° → 8.0° | 0.96 → 0.86 → 0.87 |

Over all of each capture's images, those within 1° go from 2,384 with the first
refinement to 2,433 as returned of the seoul bull's 3,230, from 14,079 to 14,511
of the dino's 16,235, from 4,432 to 4,452 of seattle's 4,966 and from 7,583 to
7,948 of Kerry Park's 8,544; those within 5° from 3,076 to 3,116, from 15,850 to
16,056, from 4,816 to 4,886 and from 8,316 to 8,498.

**Where it is worse.** The carried pose keeps the part of the image's error that
its neighbours do not share, which is all of it in the *2°* starts and much of it
in the *drift* with 3 to 10 images to carry by: carrying every image takes the
images within 1° from 1,313 to 296 of the 3,635 of those two starts, and the pose
returned has 1,468. Against the first refinement three figures are still worse on
these captures.
From the solve files 286 of 734 images are within 1° in place of 291, with 708
in place of 666 within 5°. Seattle's stuck images alone, which have 19
observations of adjusted points at the median, have 609 of 811 within 1° in place
of 611, and a median centre of 0.42% in place of 0.29%, with a median rotation of
0.26° in place of 0.27° and 758 in place of 705 within 5°. And the passes from
seattle's results leave more images over 1° ([below](#the-passes-from-the-result)).
On the large capture one of the two draws has 248 images within 1° in place of
259, with none over 5° in place of 116
([below](#carried-poses-on-a-12310-image-capture)).
Against carrying every image, 49 more of the 9,139 are over 5°.

### The rules for carrying compared

The stuck images of the same runs carried by other rules, computed by a script
from the runs' poses. It gives each image of Kerry Park its own neighbours, where
the function takes a frame's; elsewhere the two agree within 3·10⁻⁶°.

| Rule | Rotation: median, 99% | Over 1° | Over 5° | Centre: median, over 5% |
|---|---|---|---|---|
| the first refinement's pose | 0.53°, 40.3° | 2,511 | 649 | 1.23, 1,202 |
| the pose given | 0.62°, 20.0° | 2,867 | 223 | 1.50, 713 |
| carried by the 5 nearest | 0.45°, 20.0° | 2,773 | 183 | 1.03, 440 |
| **carried by the 7 nearest** | 0.44°, 20.0° | 2,783 | 175 | 1.01, 435 |
| carried by the 9 nearest | 0.44°, 20.0° | 2,777 | 175 | 1.01, 438 |
| carried by the 15 nearest | 0.44°, 20.0° | 2,780 | 175 | 1.01, 438 |
| by the 7 nearest of every fitting image | 0.43°, 20.0° | 2,606 | 160 | 0.93, 393 |

The last lets the images outside the subset that ended fitting carry too. It is
nearer here, and on the large capture below it leaves images over 5° off where
the subset's own leave none, since an image called fitting can itself be placed
wrongly.

### The reach

Which pose an image is given, by other rules, computed by a script from the
three poses of each image and their counts of observations, for the 9,139
images; and for the images not fitting on the large capture
([below](#carried-poses-on-a-12310-image-capture)), 2,285 and 855 with one call
from the drifted poses and 198 and 175 with the subset adjusted before the call,
how many are within 1° and over 5°. *Most observations* is the refined pose with
the larger count where that is over the carried pose's.

| Rule | Within 1° | Within 5° | Median rotation | Within 1°, starts 2° off | Large: within 1° | Large: over 5° |
|---|---|---|---|---|---|---|
| the first refinement's pose | 5,348 | 8,341 | 0.58° | 1,313 | 585, 259, 102, 95 | 412, 116, 38, 40 |
| the carried pose | 5,122 | 8,888 | 0.48° | 296 | 963, 250, 30, 11 | 0, 0, 0, 2 |
| the second refinement's, always | 5,651 | 8,449 | 0.45° | 1,587 | 584, 259, 103, 95 | 409, 116, 37, 40 |
| most observations, no reach | 5,974 | 8,645 | 0.34° | 1,610 | 656, 263, 103, 95 | 357, 92, 35, 33 |
| reach 2 medians | 6,033 | 8,882 | 0.31° | 1,237 | 966, 253, 99, 71 | 0, 0, 0, 2 |
| reach 3 medians | 6,180 | 8,867 | 0.30° | 1,407 | 959, 251, 121, 100 | 0, 0, 0, 2 |
| **reach 4 medians** | 6,214 | 8,839 | 0.31° | 1,468 | 966, 248, 122, 105 | 0, 0, 0, 2 |
| reach 5 medians | 6,197 | 8,815 | 0.31° | 1,495 | 967, 245, 123, 105 | 0, 0, 0, 6 |
| reach 6 medians | 6,193 | 8,797 | 0.31° | 1,519 | 946, 246, 122, 105 | 0, 0, 2, 7 |
| reach the 95% quantile | 5,932 | 8,865 | 0.33° | 1,220 | 920, 249, 120, 104 | 0, 0, 0, 2 |
| 4 medians, a lead of over 1 | 6,212 | 8,849 | 0.30° | 1,446 | 968, 248, 122, 105 | 0, 0, 0, 2 |
| 4 medians, a lead of over 3 | 6,150 | 8,864 | 0.30° | 1,356 | 968, 249, 122, 105 | 0, 0, 0, 2 |
| 4 medians, second refinement only | 6,177 | 8,824 | 0.31° | 1,442 | 964, 248, 122, 105 | 0, 0, 0, 2 |

The second refinement alone helps little: it mostly returns to the pose the
first one reached, on the large capture nearly always. The count of observations
helps on the test data and hardly at all on the large capture, where a wrong pose
finds many that agree. With the reach every rule leaves only the two images over
5° there that the carried poses leave, up to 4 medians. The medians themselves,
over the fitting images outside the subset, are 0.18° and 0.19° with one call and
1.5° and 2.2° with the subset adjusted before it, where those images start about
that much further off than the subset: a fixed angle would fit one of the two. In
place of every fitting image, the largest of the seven nearest subset images' own
distances was tried as the reach, over three observations' lead, and has 801
images within 1° from the starts 2° off and gains nothing with the subset
adjusted before the call, since the subset's images hardly moved in it.

### The passes from the result

`bundle_adjust_in_passes` over every image, from the result under each rule, for
the runs at the two larger sizes from the random subset of seed 0 and the spread
one, 221 runs that left 1,667 images not fitting:

| Pose | Images over 1° | Over 5° | Centres over 5% | Worst image nearer, further |
|---|---|---|---|---|
| the first refinement's | 391 | 53 | 104 | |
| the one given | 448 | 40 | 93 | 18, 55 |
| the carried one | 445 | 35 | 93 | 20, 64 |
| **as returned** | 400 | 31 | 96 | 25, 27 |
| 4 medians, a lead of over 1 | 403 | 34 | 99 | 26, 27 |
| 4 medians, a lead of over 3 | 422 | 35 | 97 | 26, 31 |

The last column counts the runs whose worst image ends nearer or further than
from the first refinement's poses, by more than 0.1° and a quarter of the larger
of the two. The passes bring most images to the same place from any of them. By
capture, the images over 1° go from 163 with the first refinement's poses to 159
as returned on the seoul bull, stay at 119 on the dino and at none on Kerry Park,
and go from 109 to 122 on seattle, whose images over 5° go from 19 to 10.

### Carried poses on a 12,310-image capture

The capture and the drift of [the spread choice's
measurement](#a-12310-image-capture), from two draws of the drift, with a random
subset of 1,000 images and one call of `bundle_adjust_image_subset` from the
drifted poses at three passes of 60 iterations. The passes end at that limit
without settling, all images are still about 1° off at the median, and 2,285 and
855 images outside the subset end not fitting.

| Draw | Pose | Rotation: median, 90%, 99%, worst | Within 1° | Within 5° | Centre: median, 90%, 99% | Within 5% |
|---|---|---|---|---|---|---|
| 0 | the first refinement's | 1.92°, 9.4°, 25°, 143° | 585 | 1,873 | 1.44, 5.9, 287 | 1,986 |
| | the one given | 1.43°, 3.3°, 4.0°, 4.8° | 823 | 2,285 | 1.19, 3.0, 7.1 | 2,200 |
| | carried by the 7 nearest | 1.21°, 2.8°, 4.1°, 5.0° | 963 | 2,285 | 0.85, 3.2, 22 | 2,183 |
| | carried by the 15 nearest | 1.40°, 2.8°, 4.2°, 4.9° | 818 | 2,285 | 0.91, 3.2, 7.6 | 2,181 |
| | by the 7 nearest of every fitting image | 1.20°, 3.0°, 4.6°, 9.2° | 927 | 2,272 | 0.95, 3.6, 37 | 2,117 |
| | **as returned** | 1.21°, 2.8°, 4.1°, 5.0° | 966 | 2,285 | 0.86, 3.2, 22 | 2,183 |
| 1 | the first refinement's | 1.53°, 6.0°, 18°, 35° | 259 | 739 | 1.40, 36, 295 | 625 |
| | the one given | 2.01°, 2.6°, 3.7°, 4.6° | 61 | 855 | 0.68, 2.4, 5.0 | 846 |
| | carried by the 7 nearest | 1.40°, 2.6°, 4.1°, 4.7° | 250 | 855 | 0.68, 2.3, 7.7 | 820 |
| | carried by the 15 nearest | 1.57°, 2.6°, 4.6°, 5.7° | 158 | 847 | 0.60, 2.6, 6.9 | 816 |
| | by the 7 nearest of every fitting image | 1.42°, 3.8°, 8.5°, 11.0° | 289 | 840 | 0.96, 8.0, 103 | 764 |
| | **as returned** | 1.39°, 2.6°, 4.1°, 4.7° | 248 | 855 | 0.70, 2.3, 7.7 | 820 |

542 and 146 of the images are given the first refinement's pose and the others
the carried one. Over all 12,310 images, from the first refinement's poses to
those returned, the median goes from 1.10° to 1.04° and from 0.79° to 0.80°, the
99% error from 15.4° to 3.7° and from 5.5° to 4.0°, those within 1° from 5,515 to
5,896 and from 7,221 to 7,210, and those within 5° from 11,864 to 12,276 and from
12,167 to 12,283.

**A subset adjusted before the call.** Where the subset's images were already
adjusted by a plain solve and the call is given their new poses beside the other
images' old ones, as in the runs of the spread choice's measurement, the call
itself hardly moves the subset, and there is little motion to carry by. 198 and
175 images end not fitting there:

| Draw | Pose | Rotation: median, 90%, 99%, worst | Within 1° | Within 5° | Centre: median, 90%, 99% |
|---|---|---|---|---|---|
| 0 | the first refinement's | 0.90°, 9.7°, 23°, 140° | 102 | 160 | 1.17, 102, 153 |
| | carried | 1.66°, 3.5°, 4.8°, 4.9° | 30 | 198 | 1.83, 4.2, 8.1 |
| | **as returned** | 0.81°, 2.3°, 4.8°, 4.9° | 122 | 198 | 0.98, 4.2, 8.1 |
| 1 | the first refinement's | 0.88°, 14.9°, 78°, 165° | 95 | 135 | 0.52, 135, 1.3·10⁹ |
| | carried | 2.21°, 3.0°, 3.8°, 5.1° | 11 | 173 | 0.67, 4.1, 8.8 |
| | **as returned** | 0.80°, 2.0°, 3.8°, 5.1° | 105 | 173 | 0.50, 4.1, 8.8 |

137 and 123 of them are given the first refinement's pose and 0 and 1 the
second's.
