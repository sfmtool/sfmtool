# Findings: claude/blissful-ride-nzvzc0

Findings made while changing the `audit-specs` skill to run its behavioural
findings and to start its readers in batches, on branch
`claude/blissful-ride-nzvzc0`, and outside that change.

## Hygiene

**`implement-random-idea` starts `audit-specs` and `audit-hygiene` at the same time in one checkout** (low priority)
- Location: `skills/implement-random-idea/SKILL.md`, "Inputs", item 3 ("run all three of `audit-specs`, `audit-hygiene`, and `suggest-next-steps` first — in parallel, via `Agent` subagents").
- Problem: `audit-specs` now builds the extension (`pixi run maturin develop --release`) and runs `cargo test` for claims that need a Rust compile, and `audit-hygiene` runs `pixi run cargo test -p …` and `pixi run cargo check` for its own checks. Started together in one checkout, the two compile in the same `target/` directory and wait on each other's lock, and the `maturin develop` of one replaces the extension the other is running. `audit-specs` § "Running a finding" forbids this between its own readers and says nothing about another skill run beside it. Not confirmed by running; no standard in `specs/STANDARDS.md` covers skill documents.
- Proposed fix: have item 3 run `audit-specs` and `audit-hygiene` one after the other, and only `suggest-next-steps`, which builds nothing, beside them.
- Effort: low.
- Risk: low.
