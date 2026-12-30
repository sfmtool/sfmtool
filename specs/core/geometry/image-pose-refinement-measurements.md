# Image Pose Refinement Measurements

This file records the measurements behind
[image-pose-refinement.md](image-pose-refinement.md): how close the poses
`refine_image_poses` reaches are to those the bundle adjuster reaches with
every point held, and the work each does to reach them. They were taken when
the refinement was built, step 7 of
[drafts/bundle-adjustment-scaling.md](../../drafts/bundle-adjustment-scaling.md#steps),
with a script that is not in the repository, on the four test-data ground
truths (the seoul bull's `_v02`, the dino's, seattle's and Kerry Park's
`_v02`) and on the 333-image walking video that draft measures. The walking
video's file was written by a development build whose colour model the reader
does not accept, so it was read from a copy with its colour model removed;
the refinement and the adjuster do not read the colour model.

The refinement's step then turned the camera about the world origin, with its
translation held. It now turns the camera
[about its own centre](absolute-pose.md#the-step-of-a-pose), so its iteration
counts, rows and times differ from the ones below.

## The setup

Each capture's reference poses were perturbed with three seeds, each image's
rotation by a random turn of about 0.2° (a normal draw of 0.2°/√3 per axis)
and its centre by about 0.5% of the extent of the camera centres (the norm of
their spans on the three axes), and every point was held at the reference.
σ is the capture's noise level at the reference, `median_noise` over the
residuals of every observation at the reference poses, the σ a caller has
after the adjustment that placed the points. Four calls start from each
perturbed state:

- **refine**: `refine_image_poses` at its defaults, the loss at 40, 16 and
  8 σ in turn and then the set-aside test at 5 σ.
- **refine at 8 σ**: `refine_image_poses` with `loss_scale_sigmas = [8]` and
  no set-aside test, one solve per image.
- **solve at 8 σ**: `bundle_adjust_solve` over every observation at σ and a
  loss scale of 8 σ, with every point held, so that only the poses move: the
  same cost as refine at 8 σ, minimized over all the images at once.
- **passes**: `bundle_adjust_in_passes` at its defaults with every point
  held, the bundle adjuster's own form of what the refinement does: the same
  loss schedule, and between solves the decision steps, the mismatch test
  among them.

The poses are compared without an alignment, since the held points fix the
frame. *Work* is counted in Levenberg–Marquardt iterations, each a
linearization, and in rows linearized, an iteration's observations: for the
refinement the sum over images of each image's iterations times the
observations in its last solve, and for the adjuster its iterations, as its
progress counts them, times the capture's observations. Both are
approximate, since the observations in a solve change between solves, but
they count the same projection and Jacobian evaluations, which both read from
the same code. An adjuster's iteration also forms and factors the reduced
camera system over every image, which a refinement's 6×6 system per image
does not.

Wall-clock times are the best of three runs on a machine heavily loaded by
other work, so they are a rough guide only.

## Agreement and work

The ranges are over the three seeds.

| Capture | Images, observations, σ | Refine: iterations (median, worst image), rows | Passes: iterations, rows | Refine against passes: rotation (median, worst), centre (median, worst) | Best wall clock: refine, passes, solve at 8 σ |
|---|---|---|---|---|---|
| seoul bull `_v02` | 17, 1,220, 0.086 px | 273–290 (15–16, 22–24), 19–20 k | 11, 13 k | 5×10⁻⁵°, 0.0097°; 4×10⁻⁵%, 0.0069% | 2.0–2.5 ms, 32–40 ms, 41–50 ms |
| dino | 85, 23,432, 0.095 px | 2,207–2,259 (25–26, 41–45), 570–584 k | 14, 328 k | 2×10⁻⁴°, 0.0095°; 8×10⁻⁵%, 0.0021% | 26–37 ms, 241–396 ms, 780–1,300 ms |
| seattle | 26, 2,377, 0.049 px | 444–496 (16.5–19, 23–27), 40–44 k | 12, 29 k | 3×10⁻⁶°, 0.0029°; 4×10⁻⁶%, 0.0036% | 3.3–4.7 ms, 47–58 ms, 71–86 ms |
| Kerry Park `_v02` | 48, 3,602, 0.127 px | 838–869 (17, 37–40), 60–62 k | 17–18, 61–65 k | 3×10⁻⁵°, 0.047–0.066°; 1×10⁻⁵%, 0.0073–0.096% | 4.4–5.6 ms, 88–100 ms, 137–155 ms |
| walking video | 333, 461,633, 0.135 px | 7,919–8,084 (23, 60–105), 10.5–10.8 M | 13, 6.0 M | 5×10⁻⁵°, 0.0051°; 5–7×10⁻⁵%, 0.0068% | 0.53–0.60 s, 3.2–4.4 s, 8.4–9.8 s |

Every image of every capture ended `Fitting`, and the refinement set aside the
same number of observations from every seed (41, 291, 40, 64 and 21,767). The passes
settled in three passes on each.

**The refinement and the passes reach the same poses.** The median image's
pose differs by 10⁻⁴° or less and the worst image's by 0.01° or less, against
starts 0.28° to 0.44° off at worst, but on Kerry Park, where the worst image's
rotation differs by up to 0.066° and its centre by up to 0.096% of the extent.
That image's pose is also 0.21° from the ground truth's in both, so it is
weakly constrained by the observations both keep, and the two set aside
slightly different ones. Against the reference, the refinement's worst image
is 0.024°, 0.011°, 0.016°, 0.21° and 0.0057° off and the passes' 0.029°,
0.0038°, 0.016°, 0.21° and 0.0027°: neither reaches the reference exactly,
since an image's minimum over its own observations at the held points is not
the joint minimum the reference was solved to.

**The refinement at 8 σ and the solve at 8 σ minimize the same cost**, and
on every capture but the dino they reach the same poses, the worst image
within 2.4×10⁻⁶° and 2.3×10⁻⁷% of the extent. On the dino the
solve at 8 σ from two of the three starts stopped at its 60-iteration budget
with an image 4.8° to 5.1° off, and from the third converged with one image
0.22° from the refinement's: from starts this far off at a scale of 8 σ, one
damping factor for every image lets one image's step run away while the
others are still settling, where each image's own damping in the refinement
does not. The passes, which start at 40 σ, did not show this.

**The work.** The refinement linearizes 0.9 to 1.8 times the rows the passes
do: its images take a median of 15 to 26 iterations over three scales and
the set-aside solves, where the passes take 11 to 18 iterations over every
image at once. Each of its iterations solves a 6×6 system per image instead
of forming and factoring the reduced camera system, and its images run in
parallel, so it takes 4% to 17% of the passes' time: 0.53 to 0.60 s
against 3.2 to 4.4 s on the walking video, and 2 to 37 ms against 32 to
396 ms on the test data. On the walking video the experiment's resection by
the bundle adjuster with every point held took 3.1 to 4.3 s.

## Points away from the reference

A second run perturbed the held points too, each finite point by about 0.5%
of the extent of the camera centres, so that no pose fits the points to the
noise level of the reference. With σ measured at the reference, smaller than
the residuals the perturbed points leave at any pose, the refinement set
aside up to 1,030 of the seoul bull's 1,220 observations and 1,622 of
seattle's 2,377, and reported every image `Stuck` on the seoul bull, the dino and seattle and
32 to 36 of Kerry Park's 48, while the passes, which measure σ again from the
residuals, settled. That is the stuck test reading a σ that does not describe
the points, and why σ must be the one at which the points were placed.

With σ measured at the perturbed points and the reference poses instead
(1.47, 17.3, 0.97 and 0.82 px), every image ended `Fitting`, and the median
image's pose differed from the passes' by 6×10⁻⁶° to 0.057° and 10⁻⁵% to
0.049% of the extent. The worst image's differed by 0.15°, 8.7°, 0.55° and
0.77°, on the dino with held points 17 px from their observations, where a
pose of an image far from the start fits the displaced points about as well
as one near it, for both.
