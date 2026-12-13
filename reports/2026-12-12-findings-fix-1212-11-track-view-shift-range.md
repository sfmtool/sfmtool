# Findings: fix-1212-11-track-view-shift-range

Findings found while making the change on the branch
`fix-1212-11-track-view-shift-range` (a Shift-click on a Track View row
selects the range from G12's anchor).

## Spec

**The glossary's *anchor* is the reference observation, and G12's is a row**

- **Location:** `specs/GLOSSARY.md`, the row **reference render** /
  **anchor**; `specs/gui/interaction-rules.md` G12; `BenchRows::anchor` in
  `crates/sfm-explorer/src/bench.rs`.
- **Problem:** The glossary says the reference observation is the **anchor**
  of a track, "in prose and in code comments". G12 uses *anchor* for the row
  a Shift-click's range runs from, and on Track View's Edited-mode table that
  row is also an observation of a bench track, so `BenchRows::anchor`, an
  observation index of a bench track, now reads like the track's reference
  observation. The glossary does not list G12's meaning, and neither does it
  rule it out.
- **Proposed fix:** Settle the word in the glossary: either add G12's
  selection anchor as a second, named meaning (with the field kept as
  `anchor`), or name the selection one differently (for example
  `range_anchor` / "the range's start") in G12, `bench.md` and the field.
- **Effort:** Small. **Risk:** None; a rename of a `pub(crate)` field and
  spec wording.
