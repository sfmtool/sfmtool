# Findings: fix-1220-46-refusal-rule

Findings made while stating when a reader may refuse a file of a version it
reads, on branch `fix-1220-46-refusal-rule`, outside that change.

## Hygiene

**`sfm camrig cp` of a `rig_config.json` with a bad rotation ends in a Python traceback**

- **Location:** [`src/sfmtool/_commands/camrig.py`](../src/sfmtool/_commands/camrig.py),
  the `cp` command's `except CamrigCpError`; `_sensor_from_rig` in
  [`src/sfmtool/camrig/from_rig_config.py`](../src/sfmtool/camrig/from_rig_config.py).
- **Problem:** The check of a `rig_config.json` accepts a
  `cam_from_rig_rotation` that holds NaN, which Python's JSON reader takes. The
  `.camrig` writer then refuses the quaternion with a `ValueError`, which the
  command does not catch, so the user sees a traceback that ends in
  `ValueError: Invalid format: sensor 1 quaternion is not unit length (norm
  NaN)` and does not name the entry of `rig_config.json`. No file is written.
  Confirmed by running it on two folders of three seoul_bull images.
- **Proposed fix:** Refuse a rotation or translation that is not finite, or a
  rotation whose length cannot be computed, in `validate_rig_config`, with an
  error that names the sensor and the key.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-24): **Done** — `validate_rig_config` refuses a rotation,
> translation or `camera_params` that is not finite, and a rotation whose
> length is more than 0.1 from 1, naming the sensor and the key, and `sfm
> camrig cp` reports any refusal of the `.camrig` writer as its error, branch
> `fix-1220-47-rig-pose-finite`._

**`verify_sfmr` passes a camera whose parameters are not its model's**

- **Location:** `crates/sfmtool-sfmr-format/src/verify.rs` and `write.rs`;
  [`specs/formats/sfmr-file-format.md`](../specs/formats/sfmr-file-format.md)
  § "4. Cameras".
- **Problem:** Reading a `.sfmr` refuses a camera with a parameter its model
  does not define, but the format crate's writer does not refuse it,
  `verify_sfmr` does not report it, and the spec does not state the rule, as
  `format-versions.md` § "Refusing a file that breaks a rule" asks. Confirmed
  by adding a parameter to a file's camera. No released command that writes
  such a file is known.
- **Proposed fix:** State in the spec that `parameters` holds exactly its
  model's keys, and check it in the writer and the verifier.
- **Effort:** Medium, since the camera-model registry is in `sfmtool-core`,
  above the format crate.
- **Risk:** Low.

**A NaN sensor pose is accepted in a `.sfmr`, and a NaN sensor translation in a `.camrig`**

- **Location:** the readers, writers and verifiers of
  `crates/sfmtool-sfmr-format` and `crates/sfmtool-camrig-format`;
  `src/sfmtool/camrig/`, which `sfm camrig cp` runs.
- **Problem:** The `.sfmr` reader and `verify_sfmr` accept a rig whose sensor
  rotation is NaN, and `sfm camrig cp` writes a NaN sensor translation, which
  the `.camrig` reader and verifier accept. Every projection through such a
  sensor is NaN. Reported by the audit of this branch.
- **Proposed fix:** Refuse sensor poses that are not finite in both formats'
  writers, readers and verifiers, state it in both specs, and follow
  `format-versions.md` § "Refusing a file that breaks a rule" for files that a
  released command could write.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-24): **Done** — the writers, readers and verifiers of both
> formats refuse a sensor pose that is not finite or a sensor quaternion that
> is not of unit length, and both specs state the rule and which released
> commands could break it, branch
> `fix-1220-47-rig-pose-finite`._
