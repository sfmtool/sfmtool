# Findings from branch `colour-model-joint-keep-rule`

Findings made while changing the rule that keeps a camera's vignetting in
the colour calibration, on branch `colour-model-joint-keep-rule`, outside
that change.

## Hygiene

**A response that no data determine is fitted as rounding noise, and what the calibration says of it depends on the photographs' bytes**
- Location: `crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs`, `Fitter::fit`; `crates/sfmtool-core/src/reconstruction/colour_model/fit.rs`, `System::solve`.
- Problem: a camera's response coefficient is read only from how much the views of a point differ in their fitted gains. Where they do not differ (photographs at one exposure with little vignetting), the response regressor is nearly the same for every view of a point, its column is nearly a multiple of the point terms, and the solve returns an increment of rounding size or one that overshoots. This branch stops a fit that holds a response from ending on its first round, where the regressor is exactly the same for every view of a point by one camera, so such a fit is no longer reported converged after one round with a coefficient of about `1e-17`. It does not make the fit say that the data determine no response. On the demo scene the half fits with the response enter a cycle of period two and the reason is `not_converged`; with −1, 0 or +1 added to a random tenth of the stored values of its photographs the reason was `not_better` in one of five runs, and in one of five with the same added to every value (measured on this branch through `SfmrReconstruction.calibrate_colour_model`). On photographs whose views of each point have exactly equal gains the regressor is the same in every round, so the fit would end on its second round with a coefficient of rounding size and `converged` true; this case is not confirmed by running. No reason says "nothing determines this coefficient": `NoData` is given only for a camera with no texel above the level a response starts at.
- Proposed fix: have the fit measure, per camera and round, how much the response regressor varies within points against its size, and leave the coefficient as it is in a round where that is under a floor. A camera whose coefficient no round could read gets `NoData`, before the half fits are compared. This changes how a response is fitted in its first round (the solve then holds no response there), so the fitted numbers of every file with a response move in their last digits, and the floor needs a value with a reason.
- Effort: medium.
- Risk: medium: every response fit changes in its last digits, and the floor is a new constant.

**The jackknife's groups are fewer than the photographs on a capture of eight photographs or fewer**
- Location: `crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs`, `jackknife_group`.
- Problem: an image's group is a hash of its index modulo 8, so on a small capture several photographs share a group while other groups are empty: images 0 to 5 fall in five groups, and images 0 to 7 in six (computed from `splitmix64`). The standard error of a response needs three groups and the significance of a vignetting four, and with five groups a vignetting is kept only at an `F` of 19.2 or more. A camera of eight photographs or fewer therefore reads its standard errors from fewer refits than its photographs allow, and one of four to seven photographs can fall under a minimum that a refit per photograph would meet. This is a limit of the calibration as specified ([colour-model.md § "What is kept"](../specs/core/reconstruction/colour-model.md#what-is-kept)), not a breach of a standard.
- Proposed fix: give each photograph of a camera its own group where the camera has eight photographs or fewer (a delete-one-photograph jackknife), and keep the hash for more. The response's `z` on the checked-in files does not change, since each has more than eight photographs per camera; the demo scene's five photographs are already in five groups.
- Effort: low.
- Risk: low: the grouping is per camera then, so a refit leaves out views of one camera's photograph only where cameras have few photographs.

> _Status (2026-12-21): **Done** — a camera of eight photographs or fewer (images with a used view) has each of them in a group of its own, in `jackknife_groups`; such cameras take the eight groups in turn, so there are still at most eight refits, and a camera of more keeps the hash, branch `fix-1220-16-jackknife-small-cameras`._

## Spec

**The response's measurements over other splits and groupings on `kerry_park`'s first ground truth were taken with camera 1's vignetting out of the model**
- Location: `specs/core/reconstruction/colour-model.md`, § "The held-out leftover" (the table of the response on the checked-in reconstructions, columns of the seven groupings and of the refit per photograph) and § "The limits of the response, as measured" (the figures over seven splits of the points).
- Problem: those figures were measured on 2026-12-15 by code that is not in the tree, when the calibration kept no vignetting for camera 1 of `kerry_park`'s first ground truth. The calibration now keeps it, which moves that file's coefficients by 0.02 and 0.10 and its default `z` from 15.02 and 15.49 to 15.48 and 15.69. The table's default `z`, coefficients and leftovers are updated and a note under it says what the other columns were measured with; the ranges themselves, and the seven-split figures for that file in the limits section ("by 11% to 29% on `kerry_park`'s cameras"), are not measured again.
- Proposed fix: run the measurement again for `kerry_park`'s first ground truth under the calibration as it is, and replace the two ranges and the note.
- Effort: low, given the measurement code.
- Risk: none to the code.
