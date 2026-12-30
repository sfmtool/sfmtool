# Findings: surface-keeps-main-piece

Findings made while making the Masked Plane Normal keep the largest piece of a
measured surface, on branch `surface-keeps-main-piece`, outside that change.

## Hygiene

**A surface can still be stored with only the centre's few texels**
- Location: `keep` in `crates/sfmtool-core/src/bench/normal/masked_plane/surface/membership.rs`; step 4 of [masked-plane-normal.md](../specs/core/bench/masked-plane-normal.md) § "Which texels are the surface".
- Problem: the largest piece is taken among the anchored members, and anchoring keeps only the members nearest the measured component that holds the centre. Where that component is a few texels, the members around it, anchored on other measured components, are all left out. With the colour reading on, after calibrating each file, kerry_park v02's point 330 is stored with 4 of 576 texels and dino_dog_toy's point 535 with 13, though nearly every texel of both patches is a member. With the default ZNCC reading none of the 2,107 surfaces measured over the four ground truths has 20 texels or fewer.
- Proposed fix: a needs-decision item. Decide whether a member anchored on another measured component may join the surface, for example where that component's heights continue the plane of the centre's, or whether a surface under some share of the patch is not measured.
- Effort: medium.
- Risk: medium: it changes which texels are stored at points measured today, so the four ground truths need comparing before and after.
