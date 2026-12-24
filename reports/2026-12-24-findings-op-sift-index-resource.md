# Findings from `op-sift-index-resource` (2026-12-24)

Found while adding what one run reads and the SIFT index resource to
`sfmtool-ops` on the branch `op-sift-index-resource`. Not fixed there, since
that change adds only those two pieces.

## Hygiene

### An `Op` cannot be implemented outside `sfmtool-ops`

- **Location:** `crates/sfmtool-ops/src/text.rs`, `VersionLabel::around`, and
  `crates/sfmtool-ops/src/op.rs`, `Op::text`.
- **Problem:** `Op` is a public trait, and its required method `text` returns
  an `OpText` whose `label` is a `VersionLabel`. `VersionLabel`'s fields are
  private and its one constructor, `around`, is `pub(crate)`, so code outside
  the crate cannot build a label and cannot implement `Op`, except by taking
  the label of another op's text. This breaks no standard in
  [`specs/STANDARDS.md`](../specs/STANDARDS.md); it is a gap between what the
  public interface offers and what it allows.
  [`specs/ops.md`](../specs/ops.md) does not say whether an op can be defined
  outside the crate. The integration tests in `crates/sfmtool-ops/tests/` are
  outside it in this sense, so a test of the `Op` contract on an op defined
  for the test has to be a unit test, as
  `crates/sfmtool-ops/src/context/tests.rs` is.
- **Proposed fix:** decide which is meant. If every op is defined in the
  crate, say so in `specs/ops.md` and in `Op`'s doc comment. If an op can be
  defined elsewhere, make `VersionLabel::around` public.
- **Effort:** S. **Risk:** low.
