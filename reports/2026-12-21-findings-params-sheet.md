# Findings: params-sheet

Findings made while building the property sheet model of `sfmtool-params`,
on branch `params-sheet`, outside that change.

## Spec

**A tagged variant's field can default to a value outside its own range**
- Location: `crates/sfmtool-params-derive/src/expand.rs` (`expand_tagged`,
  the field default from `variant_field_default`), `specs/params.md` §
  "Field types" and § "The property sheet model", and the test struct
  `Start::Ring { #[param(range = 1..=16)] count: u8, .. }` in
  `crates/sfmtool-params/tests/derive.rs`.
- Problem: a variant's field defaults to its Rust type's `Default`, since
  Rust gives a variant no default of its own. A field whose range excludes
  that value, as `count` above excludes 0, gets a default its own check
  refuses: `to_json_schema` publishes `"minimum": 1, "default": 0`, a value
  that leaves the field out fails `from_value`, and a property sheet's
  variant switch produces a value with a problem on that row. The spec
  states this; nothing stops a settings struct from declaring it. No rule
  in [`specs/STANDARDS.md`](../specs/STANDARDS.md) covers it.
- Proposed fix: either a `#[param(default = <literal>)]` attribute for a
  variant's field, read by the derive in place of `Default`, or a
  `Schema::check_defaults` that a test of each settings struct calls, as
  `check_conditions` is called, refusing a default its field's checks
  refuse. Decide before the derive goes on core's `*Options` structs, where
  a tagged variant's fields with ranges are likely (the normal steps'
  choices).
- Effort: small for either.
- Risk: low; no crate of the workspace derives `Params` yet.

**A sheet edit of an `f32` field keeps more precision than the field holds**
- Location: `crates/sfmtool-params/src/sheet/edit.rs` (`checked`, the
  `FieldType::Float` arm) and `crates/sfmtool-params/src/field.rs`
  (`impl ParamField for f32`, `to_field_value`).
- Problem: `FieldType::Float` does not say whether the Rust type is `f32` or
  `f64`, so `Edit::Set(json!(0.1234567891))` on an `f32` field stores that
  number, while `from_value` followed by `to_value` writes the `f32`'s
  shortest decimal, `0.12345679`. The sheet then shows a value the struct
  cannot hold, and a value read back from the struct compares unequal to the
  one the sheet stored. Found by reading the code; not confirmed by running.
- Proposed fix: record the precision in the field type (`Float { f32: bool
  }` or a width), and have `checked` round an `f32` field's value through
  `f32` as `to_field_value` does.
- Effort: small.
- Risk: low; it changes `FieldType::Float`'s shape, which only this crate
  matches on today.
