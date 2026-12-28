# Findings: fix-1226-20-damaged-files-named

Findings made while making the errors of the `.sfmr`, `.matches`, `.camrig`
and `.kdf` readers name the file, on branch `fix-1226-20-damaged-files-named`,
outside that change.

## Hygiene

**A damaged `.sfmr-patch.json` file gives an error that does not name the file**

- **Location:** `read_sfmr_patch` in
  [`crates/sfmtool-sfmr-patch-format/src/read.rs`](../crates/sfmtool-sfmr-patch-format/src/read.rs),
  which `read_sfmr_patch_metadata` also calls.
- **Problem:** On a file whose text is `{bad`, `sfmtool.fileio.read_sfmr_patch`
  and `read_sfmr_patch_metadata` raise `OSError` with only "JSON error: key must
  be a string at line 1 column 2", and on one whose text is `{}` with only
  "Invalid format: the file's format is None, not "sfmr-patch"". Confirmed by a
  run of each. A file that cannot be opened is named already. The other five
  formats name the file in every such error
  ([archive-io-crate.md § Naming the file in an error](../specs/formats/archive-io-crate.md#naming-the-file-in-an-error)).
- **Proposed fix:** Give `SfmrPatchError` the `InFile` variant the other five
  error types have, added in `read_sfmr_patch` and not in `parse_sfmr_patch`,
  which has no path, and classify it by its source in
  [`format_errors.rs`](../crates/sfmtool-py/src/format_errors.rs). Check that
  no caller of `read_sfmr_patch` then prints the path twice.
- **Effort:** Small.
- **Risk:** Low.
