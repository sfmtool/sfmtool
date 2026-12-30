# Findings from the viewer-coverage job's colour model wait

Findings recorded while making the change on the branch
`viewer-coverage-colour-model-wait`, which makes a window test open a stored
colour model instead of calibrating one. They are outside that change.

## Spec

**The `viewer-coverage` job takes up to an hour, not 20-35 min**
- Location: `specs/gui/architecture.md` § "Testing" ("the two suites take about 20-35 min"), and the same figure in `.github/workflows/ci.yml` (the comments on `viewer-coverage` and on `ci-ok`), `scripts/coverage.sh`, `AGENTS.md` (twice), `CONTRIBUTING.md` and `codecov.yml`.
- Problem: in seven completed runs on `main` between `4b54c218c` and `a04cff848`, all on 2026-12-30, the job's log spans 22, 25, 25, 30, 46, 56 and 61 min. Most of the difference between them is the lib tests, which took from 795 s to 2883 s; `ui_basic` took from 117 s to 238 s, of which about 30 s was the test that failed. The longest run used two thirds of the job's `timeout-minutes: 90`. Why the lib tests' time differs by a factor of 3.6 between runs was not looked into; a difference between the runners is a suspicion, not confirmed.
- Proposed fix: state the measured range in the six files. Separately, look at the lib tests that the job's logs report as "has been running for over 60 seconds" for ones that cost more than their assertions need ([STANDARDS.md](../specs/STANDARDS.md#tests-cost-what-their-assertions-need)).
- Effort: small for the text, medium for the tests. Risk: low.
