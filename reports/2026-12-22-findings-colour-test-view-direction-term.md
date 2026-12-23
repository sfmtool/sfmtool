# Findings: colour-test-view-direction-term

Findings made while adding the view-direction term to clearing inconsistent
colour, on branch `colour-test-view-direction-term`, outside that change. The
finding was made by reading the code and the specs, not by measuring it.

## Hygiene

**Count a colour record's error once in the expected error of the colour test**
- Location: `crates/sfmtool-core/src/reconstruction/inconsistent_colour/statistic.rs` (`expected_variance_at`); `specs/core/reconstruction/clear-inconsistent-colour.md` § "The statistic", step 4; `specs/core/reconstruction/colour-model.md` § "The held-out leftover".
- Problem: the expected error of a difference holds both the calibration's held-out leftover (`κ_c`, `κ_x`) and the record error `S_p` from the standard errors of the images' colour records. The held-out leftover is the robust standard deviation of the held-out residuals of views read through a model fitted to the other half of the points, so each residual holds the error of that model's image records, and nothing takes that part off. The record error of an image is therefore in the expected error twice: once inside the leftover, at the size of a half fit's, and once as `S_p`.
- Proposed fix: take the records' part out of the leftover before it is used beside `S_p`: subtract, from the leftover's variance, the typical variance the half fits' records add to a residual, with the calibration giving that figure; or leave `S_p` out for an image whose standard error is near the typical one. Compare the flags of the four ground truths before and after.
- Effort: medium.
- Risk: medium: the colour test, its stored form and the masked-plane normal's colour rule all read it. On the ground truths the standard errors are small beside the leftover (at most 0.016 stops against 0.085 on `seoul_bull_sculpture`), so little should change there.
