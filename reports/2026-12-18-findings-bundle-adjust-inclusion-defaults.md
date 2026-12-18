# Findings: bundle-adjust-inclusion-defaults

Findings found while measuring the defaults of the passes and the decision
steps, step 2c-iii of
[specs/drafts/bundle-adjustment-inclusion.md](../specs/drafts/bundle-adjustment-inclusion.md),
on the branch `bundle-adjust-inclusion-defaults`.

## Spec

**The passes settle after one pass while σ is still far above the noise**

- **Location:** the settled test in `bundle_adjust_in_passes`,
  [crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs](../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs)
  (`!resected_any && !newly_stuck && report.changed_fraction <= options.settled_fraction`);
  [specs/core/geometry/bundle-adjustment.md § The passes](../specs/core/geometry/bundle-adjustment.md#the-passes),
  "When the passes stop".
- **Problem:** The passes settle on their decisions alone. On a 260-image
  subset of a walking capture, from a start with every image turned 0.2° and
  moved 0.5% of the extent, the first σ, read at the start, was 23.6 px, so
  the first solve ran at a loss scale of 40σ, about 940 px. It converged by
  its own test with σ at 14.7 px (the noise is about 0.19 px). At that σ the
  mismatch and track tests set aside 0.006% of the observations, no image was
  stuck, and the passes settled after one pass, 2.07° off at worst. Run on
  with a `settled_fraction` of 0, the third pass reached 0.21 px. No setting
  of the defaults avoids it, at 0.001 or 0.003. Measured in
  [bundle-adjustment-measurements.md § The walk subset from a perturbed start](../specs/core/geometry/bundle-adjustment-measurements.md#the-walk-subset-from-a-perturbed-start).
  The draft lists it as an open question.
- **Proposed fix:** Do not settle before the pass that reads the last entry
  of `loss_scale_sigmas`, or while σ fell by more than a set share in the
  pass (for example a tenth). The first is one comparison and keeps the
  tests' pass counts where the scenes start sound; the second also covers a
  caller's one-entry loss list. Measure either on the captures of the
  measurements' section before choosing.
- **Effort:** Small (the rule), Medium with the measurements.
- **Risk:** Low to medium: it adds passes where the decisions settle early,
  and changes the pass counts some tests assert.

**The resection keeps poses fitted to observations the camera model cannot place**

- **Location:** the keep test of `resect_stuck_images`,
  [crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/resection.rs](../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/resection.rs);
  [specs/core/geometry/bundle-adjustment.md § The resection of stuck images](../specs/core/geometry/bundle-adjustment.md#the-resection-of-stuck-images),
  "The keep test".
- **Problem:** On a 62-image capture from a two-fisheye camera modelled with
  `OPENCV_FISHEYE`, 13% of the reference's observations are 100 to 170 px
  from their points, all in the outer ring of each image, and 12 images have
  under half of their observations within 5σ. The image classes call them
  stuck and the resection keeps, pass after pass, a pose at which strictly
  more observations fit: 24 poses kept in 8 passes from the reference, which
  leaves the worst image 4.4° and a centre 25% of the extent off, against
  0.44° with the resection off. No value of `stuck_fraction` (0 to 0.6),
  `leave_stuck_fraction` or the consensus floor separates these images from
  a displaced one, which the resection must still bring back. Measured in
  [bundle-adjustment-measurements.md § A camera model that fails over part of each image](../specs/core/geometry/bundle-adjustment-measurements.md#a-camera-model-that-fails-over-part-of-each-image).
  The draft lists it as an open question.
- **Proposed fix:** Strengthen the keep test, for example to keep a new pose
  only where its share within the test reaches `leave_stuck_fraction`, so
  that a pose which still leaves the image stuck is not kept, or only where
  the next solve's cost over the image's observations falls; and do not
  resect again an image whose kept pose the last pass's solve did not free.
  Measure on the 62-image capture and on displaced images.
- **Effort:** Medium.
- **Risk:** Medium: a stricter test can leave a displaced image whose
  observations are partly mismatched where it is.
