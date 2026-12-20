# Findings: bundle-adjust-passes-consensus-start

Findings made while adding the consensus start to the adjustment in passes,
on branch `bundle-adjust-passes-consensus-start` (PR #1774), outside that change.

## Spec

**The passes leave a ranged point off its sphere when every observation of it is set aside**
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs` (`bundle_adjust_in_passes`); the snap that makes up for it is in `crates/sfmtool-core/src/reconstruction/bundle_adjust.rs` (the rebuild of a ranged point with no observation in the final solve's kept set).
- Problem: a ranged point at a finite distance whose observations are all set aside, or all left out by the guard, takes no part in the solves, which move its reference cameras without it, so `bundle_adjust_in_passes` hands it back at a distance from its reference origin other than the caller's. The reconstruction-level adjustment snaps such a point back onto its sphere after the passes, and `specs/core/reconstruction/bundle-adjust.md` says so, but `specs/core/geometry/bundle-adjustment.md` § "The passes" says nothing about it, and a caller of the passes themselves, such as the adjustment step or a binding user, gets the point off its distance. Seen on the passes' synthetic scene while this change was being built, when the consensus start placed only free points again: a ranged point left where moved keypoints had placed it ended 4.39 units from its reference where its distance was 4.62, once the solves, read at the clean σ, left all its observations out. The change now places ranged points at their distance too, which avoids that case, but not every way a ranged point's observations can all be set aside.
- Proposed fix: rebuild such a point on its sphere at the end of the passes, as the reconstruction-level adjustment does, and drop the reconstruction-level copy; or state the behaviour in the passes' spec.
- Effort: small.
- Risk: low.
