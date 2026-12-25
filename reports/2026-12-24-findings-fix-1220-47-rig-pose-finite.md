# Findings: fix-1220-47-rig-pose-finite

Findings made while refusing rig sensor poses that are not finite, on branch
`fix-1220-47-rig-pose-finite`, outside that change.

## Hygiene

**`sfm xform --scale nan` and `--scale inf` are accepted**

- **Location:** `ScaleTransform.__init__` in
  [`src/sfmtool/xform/_scale.py`](../src/sfmtool/xform/_scale.py).
- **Problem:** The check is `scale <= 0`, which NaN and infinity pass. Confirmed
  by running it on kerry_park's `_v01`: `--scale nan` exits 0 and writes a file.
  `--scale inf` did too, and now fails when the file is written, because the
  scaled sensor translations are not finite; on a reconstruction without a rig
  nothing refuses it.
- **Proposed fix:** Refuse a scale that is not finite and positive, where the
  option is parsed.
- **Effort:** Small.
- **Risk:** Low.

## Spec

**The `.sfmr` spec does not say what an image pose that is not finite means**

- **Location:** [`specs/formats/sfmr-file-format.md`](../specs/formats/sfmr-file-format.md),
  `images/quaternions_wxyz` and `images/translations_xyz`; `SfmrImage::is_posed`
  in [`reconstruction/data.rs`](../crates/sfmtool-core/src/reconstruction/data.rs).
- **Problem:** The code reads an image whose rotation or translation is not
  finite as an image without a pose, and adding images to a reconstruction
  stores NaN for them. The spec says only that the quaternions are unit, so
  another reader cannot tell such a row from a fault. The writer, reader and
  verifier also accept a finite image quaternion that is not of unit length,
  or is zero, which the spec does not allow. Confirmed by writing, reading and
  verifying files with each.
- **Proposed fix:** State in the spec that a row that is not finite is an image
  without a pose, and refuse a finite quaternion that is not of unit length.
- **Effort:** Small.
- **Risk:** Medium: a stricter reader needs a check of every writer first.
