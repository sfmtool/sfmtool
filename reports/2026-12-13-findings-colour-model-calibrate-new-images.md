# Findings from branch `colour-model-calibrate-new-images`

Found while making the change on branch `colour-model-calibrate-new-images`,
which adds the calibration of the images a colour model holds as not
calibrated against its other records
(`crates/sfmtool-core/src/reconstruction/colour_model/calibrate_images.rs`).
These findings are outside that change.

## Spec

**A joint colour calibration's records move by more than their standard errors when a few images are left out**
- Location: `crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs` (`calibrate_from_tiles`, the standard error at `image_record_standard_errors_stops_rgb` and the per-camera decision on vignetting); `specs/core/reconstruction/colour-model.md` § "What is kept" and § "The held-out leftover".
- Problem: on `seoul_bull_sculpture`'s first ground truth with the default options, a joint calibration of all 17 images and one with images 2, 9 and 14 (by index, from 0) given no photograph disagree on the other 14 records by up to 0.041 stops, once the two are put in one frame by the mean difference per channel. The differences are not scatter: the records of images 0 to 8 are lower by 0.016 to 0.030 stops in R and G and those of images 10 to 16 higher by 0.023 to 0.041. The largest standard error the calibration of all 17 reports is 0.023 stops, and the spec quotes it as "under a quarter of its channel's leftover". The camera's vignetting moves too: at a radius of 0.8 the R curve is −0.14 stops in one calibration and −0.21 in the other. The spec says the standard error is optimistic because nearby patches share part of the leftover; it does not say that the exposure of one part of an image sequence relative to another, or the vignetting curve, can move by more than the error it reports. On `dino_dog_toy`'s ground truth, with 4 of 85 images left out, the other records move by at most 0.013 stops. Which of the two effects (few points joining the two halves of the bull sequence, or the vignetting curve trading against the records) causes the movement on the bull was not separated.
- Proposed fix: measure it before deciding. Leave each image, and each run of three, out of the joint calibration of the four checked-in datasets and read how far the other records and the curve move, with vignetting fitted and with it off. If the movement is past the reported standard errors on more than the bull, either report a standard error that includes it (from the leave-out runs, or from the normal equations of the fit rather than each image's own views) or say in the spec what the reported figure does not cover. The draft's stage 2 adds each image's standard error to its expected error, so a figure that reads low makes that reading too strict.
- Effort: medium (a measurement script and a spec paragraph; more if the standard error changes).
- Risk: low. No reading uses the model yet.
