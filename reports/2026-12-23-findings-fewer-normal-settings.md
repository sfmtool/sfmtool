# Findings: fewer-normal-settings

Findings made on branch `fewer-normal-settings` while cutting the settings of
the three bench normal steps, outside that change.

## Hygiene

**A refused number is explained with Rust's range notation**
- Location: the `OutOfRange` arm of the `Display` of `ParamsErrorKind` in `crates/sfmtool-params/src/error.rs`, whose `range` is a `Range` written as Rust writes a range.
- Problem: a number at a limit that is not itself allowed is refused as "90.0 is outside the range 0.0..90.0". A reader who does not know Rust's `..` against `..=` is not told that 90 itself is refused, and reads the message as wrong. A property sheet, an MCP reply, the command line and Python all show this text. The settings of the ops that the surfaces now take have no such limit, so the text is reached only by a later op or by the settings of `FitOptions` and `DisFlowParams`, which no surface takes yet.
- Proposed fix: write the range in words, as the tooltip of a property sheet does ("at least 0 and below 90"), in one function that both use, and change the tests and `specs/params.md` § "Errors" that quote the text.
- Effort: small.
- Risk: low; several specs and tests quote the present text.
