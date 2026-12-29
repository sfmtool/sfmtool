# Findings: sfmr-label-rule

Findings made on the branch `sfmr-label-rule`, which gives the `.sfmr` format
one rule for stored labels
([`sfmr-file-format.md` § "Labels"](../specs/formats/sfmr-file-format.md#labels)).
The rule covers the labels of measurements and annotations; the findings are
about other text that a person or a caller writes.

## Spec

**The names of rigs and sensors are stored with no rule for their text, and
only the `.sfmr` writer checks that they agree with the rig**

- **Location:** `rigs/metadata.json.zst` in
  `specs/formats/sfmr-file-format.md` § "5. Rigs (Optional)" and
  `RigDefinition` in `crates/sfmtool-sfmr-format/src/types.rs` (`name`,
  `ref_sensor_name`, `sensor_names`), checked in
  `crates/sfmtool-sfmr-format/src/write.rs`; `name` in
  `specs/formats/camrig-file-format.md` and
  `crates/sfmtool-camrig-format/src/types.rs`.
- **Problem:** the `.sfmr` writer checks that `sensor_names` has
  `sensor_count` entries and holds `ref_sensor_name`, and nothing about the
  text: a rig or sensor name may be empty, hold a control character or a
  newline, or be of any length. `read.rs` and `verify.rs` of the same crate
  name neither `sensor_names` nor `ref_sensor_name`, so the two checks the
  writer makes are not made of a file, though the spec says that
  `ref_sensor_name` must match an entry of `sensor_names` and that there is
  one name per sensor. A `.camrig` file's `name` is unchecked too; its spec
  says only that it may be empty. Found by reading the code; no crafted file
  was run.
- **Proposed fix:** make the writer's two checks in one function that the
  reader and the verifier call too, and decide whether these names take the
  label rule. A released sfmtool wrote rigs, so a rule on their text also has
  to say what the holder of a file that breaks it does
  ([`format-versions.md`](../specs/formats/format-versions.md#refusing-a-file-that-breaks-a-rule)).
- **Effort:** small for the two checks; the rule on the text needs a decision.
- **Risk:** low; a file whose names disagree with its rig would be refused.

**A bench item's label has no length limit and may hold a line break**

- **Location:** `check_label` in `crates/sfmtool-core/src/bench/mod.rs`, and
  `specs/core/bench/bench.md`, "A label a caller names is checked".
- **Problem:** `check_label` refuses a blank label and one with a control
  character. It accepts a label of any length, and U+2028 and U+2029, which
  are not control characters and break a line. The item label is drawn in the
  Scene tree and the panels and written into the Action Log and version
  labels, and `rename_bench_item` takes it from the wire, so an agent can put
  a label of any length there. The item label is not written to a `.sfmr`
  file, so the label rule does not cover it. Found by reading the code; not
  run in the viewer.
- **Proposed fix:** have `check_label` also refuse a line break and a label
  past a limit, by asking the format's `validate_stored_label` or with a
  shorter limit of its own.
- **Effort:** small.
- **Risk:** low; labels a step mints itself are not checked and do not change.
