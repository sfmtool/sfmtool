# Findings: expand-track-views-python-xform

Findings made on branch `expand-track-views-python-xform` while giving the op
Expand All Track Views its Python binding and its `sfm xform` step, outside
that change.

## Spec

**A commit's record changes a point's normal in its last bit, where the spec says every other column round-trips exactly**
- Location: [`specs/core/bench/editable-track.md`](../specs/core/bench/editable-track.md), the paragraph "Two columns the commit writes are not carried across from the point", which ends "Everything else round-trips exactly"; the record is built by `point_record` in `crates/sfmtool-core/src/bench/commit.rs`.
- Problem: `sfmtool.bench.expand_track_views` on six points of the seoul_bull ground truth (`tests.conftest.with_shortened_tracks`) writes the three points that gain an observation with a normal that differs from the stored one by up to 6e-8 in a component (`-0.47535350918769836` against `-0.47535353899002075`), while their positions are equal bit for bit. The record's normal is computed again from the patch frame and not carried across, so the spec's sentence does not hold for the normal. Seen through the expansion only: not confirmed by running a plain `commit` of an untouched point. The difference is in the value in memory and does not survive a save: the input and the expansion's output of that run, each saved and loaded again, have equal normals, which are also the input's normals as loaded.
- Proposed fix: say in that paragraph that the normal is written again from the patch frame and agrees with the stored one to `f32` rounding, or carry the stored normal across where the frame has not changed.
- Effort: small.
- Risk: low.
