# Findings: colour-residual-core

A finding made while adding the colour residual, on branch
`colour-residual-core`, outside that change.

## Hygiene

**The doc comment of `not_found` is on `view_out_of_range`**
- Location: `crates/sfmtool-py/src/progress/kernel_err_cases.rs`, the helpers `view_out_of_range` and `not_found` above `_kernel_err_cases`.
- Problem: `view_out_of_range` opens with the line "A photograph read that failed for a reason other than a cancel.", which describes `not_found`, followed by its own line "An image index past the views, the input error the patch kernels refuse.". `not_found` below it has no doc comment.
- Proposed fix: move the first line onto `not_found`.
- Effort: small.
- Risk: low.
