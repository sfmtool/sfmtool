# Findings: operations-draft-spec

Findings made while adding the field type system to the operations draft
(`specs/drafts/operations.md`), on branch `operations-draft-spec` (PR #1786),
outside that change.

## Hygiene

**`Se3Transform` is a similarity, not an SE(3) transform**
- Location: `crates/sfmtool-core/src/geometry/se3_transform.rs`
  (`pub struct Se3Transform { rotation, translation, scale }`, documented as
  "SE(3) similarity transformation: rotation, translation, and uniform
  scale"), its binding in `crates/sfmtool-py/src/geometry/se3_transform.rs`,
  and the Python `Se3Transform` that `sfm xform`'s `--rotate`, `--translate`
  and `--scale` build.
- Problem: SE(3) is the group of rigid motions, which have no scale; the
  type holds a uniform scale and applies `p' = scale · (R · p) + t`, which is
  Sim(3). `RigidTransform` in `geometry/rigid_transform.rs` is the SE(3) type,
  and its own doc says `Se3Transform` "extends rigid transforms with a uniform
  scale factor (a similarity transformation)". The name says the opposite of
  what the type holds, next to a type that is what the name says. No rule in
  [`specs/STANDARDS.md`](../specs/STANDARDS.md) covers it; it is the
  misleading name the `audit-hygiene` skill looks for.
- Proposed fix: decide a name (for example `SimilarityTransform`) in
  `specs/GLOSSARY.md` and rename the Rust type, the binding and the Python
  class as a clean break, or record in the glossary why the name stays.
- Effort: medium (a public Python name and many call sites).
- Risk: low in Rust; a Python rename breaks scripts that import the name.

**`move_camera` takes a scale it does not read**
- Location: `crates/sfmtool-core/src/reconstruction/move_camera.rs`,
  `pub fn move_camera(recon, image, world_from_camera: &Se3Transform)`.
- Problem: its doc says "A camera pose has no scale, so
  `Se3Transform::scale` is not read". A caller can pass a scale that is then
  ignored without an error; `RigidTransform`, which has no scale, is the type
  for a pose. No rule in [`specs/STANDARDS.md`](../specs/STANDARDS.md) covers
  it: the scale is ignored, not a panic.
- Proposed fix: take a `RigidTransform`, converting at the viewer's call
  site, or refuse a scale other than 1.
- Effort: small.
- Risk: low.
