# Findings: bundle-adjust-callers-growth

Findings made while moving growth, the rotation initialisation and the
scanlines race example to the adjustment in passes (step 3c-ii of
`specs/drafts/bundle-adjustment-inclusion.md`), on branch
`bundle-adjust-callers-growth`, outside that change.

## Spec

**The passes do not hold from a start whose residuals are mostly mismatches**
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs` (`bundle_adjust_in_passes`, steps 1 and 3 of each pass); its callers `grow_reconstruction` (`crates/sfmtool-core/src/geometry/reconstruction_growth.rs`) and `rotation_init` (`crates/sfmtool-core/src/geometry/rotation_init.rs`), which therefore still run `GROW_SCHEDULE` and `DEFAULT_SCHEDULE`.
- Problem: the passes read σ at the start over the observations they are given and scale the first solve's loss (40σ) and guard (20σ) by it. When more than about half of those residuals are not noise, σ is inflated many times and the first solve is close to least squares over the mismatches. The passes re-triangulate only a set-aside point, and through its set-aside observations too, so a point placed through a mismatch stays off. Measured (`specs/core/geometry/bundle-adjustment-measurements.md` § "Growth and the rotation initialisation on the passes"): growth on the dino ground truth's tracks with 30% of keypoints moved to random pixels started its first adjustment at σ 16.7 px and registered 25 of 85 images at 126° median rotation error in 122 s, against 85 of 85 at 0.68° in 3.5 s under the schedule; the finishing adjustment alone on the passes moved Kerry Park camera 0 at 30% to 6.8 m centre error against 0.32 m; `rotation_init` on a two-image core with 10% of keypoints moved started at σ about 88 px and turned the pair by 5.6° to 43°, where the schedule kept it within 0.07°. A second effect in growth: at σ about 0.2 px the guard (10σ in the run measured, the setting that did best there) leaves out most observations of an image a force-accept has just posed by P3P within 4 px, so the verification adjustment cannot pull it in and growth rejects it. This blocks step 4 (dropping the schedule): growth and the rotation initialisation are the callers that still run it by default.
- Proposed fix: a needs-decision item for the passes, not for a caller. Candidates: re-triangulate every included point before the first solve from its observations within a bound; a ceiling on the start's σ from the keypoint scale; or a first pass whose σ is read over the observations within a bound of the keypoints' own noise. Then repeat the step 3c-ii measurements (growth on the test data's tracks with 0%, 10%, 20% and 30% of keypoints moved; `rotation_init` on its far-field scenes with 10% moved) before switching growth and `rotation_init`.
- Effort: medium to large (a change to the passes, its tests and the measurements).
- Risk: medium — every caller of the passes reads the start σ.
