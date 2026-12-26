# Findings: fix-1220-56-translation-avg-leftovers

Findings made while fixing the open findings about translation averaging, on
branch `fix-1220-56-translation-avg-leftovers`, and outside that change.

## Hygiene

**Give `relative_lengths` a `&Progress`**
- Location: `crates/sfmtool-core/src/geometry/translation_averaging.rs`, `relative_lengths`; its binding in `crates/sfmtool-py/src/geometry/translation_averaging.rs`.
- Problem: each of the default 8 rounds runs up to 200 conjugate-gradient steps, each a pass over all the depth rows. Through Python, 4945 edges (500 frames, ten edges per frame) with 1,978,000 random rows, 400 an edge, took 25.5 s, measured once on a machine with other work on it. It takes no `Progress`, so a long call shows nothing and cannot be cancelled. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: `progress: &Progress` on the function, which counts its rounds and checks for cancellation in each conjugate-gradient step, the `Cancelled` variant that `TranslationAveragingError` has, and `progress=None` on the binding through `progress::run`, as `average_translations` does.
- Effort: low.
- Risk: low.
