# Findings: colour-model-record-standard-errors

Findings made while taking the noise that is not a record's own out of the
standard errors of a colour record, on branch
`colour-model-record-standard-errors`, outside that change.

## Hygiene

**Decide whether the larger of two spreads is the right floor for a record's standard errors**
- Location: `crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs` (`record_standard_errors`); `specs/core/reconstruction/colour-model.md` § "The standard errors of a record".
- Problem: an image's spread is taken as the larger of its own and the pooled one. A robust spread read from few views scatters, so where every image scatters alike the larger of the two is over the truth on average: its square is 1.23 times the truth in the common part and 1.19 times in the chromatic part with 12 views of the image, and 1.14 and 1.10 times with 40 (100,000 draws of normal errors each). It is what is left of the excess of the squared standard errors on synthetic calibrations. The rule is deliberate: a few views that happen to agree do not show that the image scatters less than the others.
- Proposed fix: combine the image's own spread and the pooled one by how well each is known, with the scatter of the spreads between images read from the data, for the standard errors alone; the rule that decides which images are calibrated can keep the larger of the two. Or decline, as the figures are on the safe side and the correlation of nearby patches errs the other way.
- Effort: medium.
- Risk: low: the standard errors feed only the record error term of the colour test, which is small.
