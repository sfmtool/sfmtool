---
name: audit-specs
description: Audit every spec in specs/ against the corresponding code and produce a consistency report. Use when the user asks to check spec/code drift, verify specs are still accurate, or review the state of specifications.
---

# Audit specs against code

Walk every specification and design document under `specs/`, compare each to the code that implements it, and produce a single consolidated report. The user documentation is in the sfmtool/sfmtool.github.io repository and is not part of this audit.

## Scope

There are ~120 specs. Reading every one against its code exhausts the context
window and produces a report nobody finishes, so the audit runs at two depths:

- **Every spec, mechanically.** The checks under "Mechanical checks" below run
  over the whole corpus. They cost almost no context, they are the report's
  evidence, and they are what makes a bounded run trustworthy: nothing is
  *unexamined*, only un-read.
- **A sample, deeply.** Around ten specs get the full spec↔code reading. How they
  are chosen is under "Choosing the sample".

The deep pass is bidirectional:

- **Spec → code.** For each sampled file under `specs/` (recursively — `specs/cli/<category>/`, `specs/core/<module>/`, `specs/formats/`, `specs/gui/`, `specs/workspace/`) — locate the implementing code and compare.
- **Code → spec.** Every significant code surface — CLI commands in `src/sfmtool/_commands/`, crates in `crates/`, modules in `src/sfmtool/`, user-facing file formats — check whether a spec or doc covers it. This half stays exhaustive but shallow: it is a coverage list, built from the import/command inventory, not a per-surface essay. Unspecced code is a first-class finding, not a footnote.

### Choosing the sample

Two pools, in this order:

1. **Mechanical hits go in regardless.** A spec whose documented default
   disagrees with the code, or that shares dozens of prose lines with its
   implementation, has earned a read — it should not need luck to get one. These
   are evidence, not a sample.
2. **Random fill, from what has been audited least recently.** Take the rest of
   the budget at random from specs not covered by recent spec-audit reports.
   Prior coverage is recoverable from the reports themselves — no state file.

```bash
SEED=$RANDOM; N=10                     # record SEED in the report
find specs -name '*.md' ! -name 'README.md' ! -name 'TEMPLATE.md' | sort > /tmp/all.txt
grep -hoE '^### specs/[a-zA-Z0-9/_.-]+\.md' reports/*-spec-audit.md 2>/dev/null \
  | sed 's/^### //' | sort -u > /tmp/done.txt
comm -23 /tmp/all.txt /tmp/done.txt > /tmp/pool.txt   # never-audited first
[ -s /tmp/pool.txt ] || cp /tmp/all.txt /tmp/pool.txt # all covered? reopen the field
shuf -n "$N" --random-source=<(yes "$SEED") /tmp/pool.txt
```

Report the seed, the pool size, and the selected list, so the run is reproducible
and the next one can see what it skipped. Raise `N` when the user asks for a
deeper pass, and say in the report what budget was used.

Three things override the sample: a spec the user names, a spec covering code
that changed materially since the last audit — check `git log` over the
implementing paths and pull those in — and every format spec that mechanical
check 6 flags.

**Verify the sampled specs' `Non-goals` and deferral language against the code.**
A `Non-goals` bullet or a "not yet implemented" / "a natural v2" aside is a claim
about what does not exist, and it is the claim most likely to have been overtaken
by a shipped module — stale ones have turned up in consecutive audits. Roughly 14
specs carry a `Non-goals` section and 28 contain deferral language; recent runs
checked one of them between them. Check every such entry in a sampled spec, and
say in the report how many you checked, so the next run knows the size of the
gap rather than inheriting silence.

A spec and its implementing code are rarely the only two copies of a design. Doc
comments are a third, and they drift like any other. While you have both texts
open — which no other skill does — also check the three things below.

### Third copies: doc comments that re-derive the spec

The house style is: a doc comment says what the reader of *this code* needs — the
contract, the units, the invariant, the surprising bit — then links
`specs/<area>/<file>.md` for the design and the empirical justification. A doc
block that links the spec **and** re-derives its argument is a finding, and the
copy is what drifts, because nothing checks it.

Flag design rationale living outside `specs/`: why a threshold sits where it does,
what trade a parameter makes, the tuning population a default was fit on. Do not
flag ordinary API reference. A long `Args:` block on a Python-visible binding is
doing a job a spec cannot — a REPL user cannot click into `specs/`. The finding is
rationale where reference belongs, not length by itself.

The wrapper layers are where this concentrates, because a binding faces users who
have no access to the spec. When you flag one, say which of the three copies
should shrink; usually it is the wrapper, down to contract-plus-link.

### Documented defaults vs actual defaults

A spec's parameter table is the copy most likely to be silently wrong, and the
check is mechanical (see below). A default that disagrees is a **behavioural**
finding, not a documentation nit — report it as such, and say which side is right.

### Spec shape, against `specs/TEMPLATE.md`

`specs/TEMPLATE.md` gives the default order: **Purpose → Rust API → Theory →
Implementation notes → Parameters → Python bindings → Testing → Non-goals → Open
questions.** It is a default, and the template says so: a spec may drop, merge or
reorder sections where the subject is served better, and several of the best
specs predate the template and use their own vocabulary throughout.

**So do not audit for conformance.** A spec that departs and works is not a
finding, and reporting it as one trains everybody to reach for the form instead of
thinking about the reader. Ask what a reader needs and whether they can get it,
not whether the headings match. The failures below are the ones that hold
whatever arrangement a spec chose — each is something a reader is *missing*, not
something out of order. Only failure 1 is absolute; for the others, a spec that
supplies the thing under a different name, in a different place, or by a means the
template did not anticipate has satisfied them.

When you find a departure that works better than the template for its kind of
subject, say so in the report — that is a proposed amendment to
`specs/TEMPLATE.md`, and it is more valuable than most findings.

1. **An opening that assumes the reader is already inside.** The first paragraph
   is for someone who has read none of the other specs — a competent engineer who
   knows roughly what SfM is and nothing about this codebase's vocabulary. Read it
   cold, deliberately forgetting the rest of the corpus, and ask: *can I say what
   this is for, and whether it is the spec I wanted?*

   Concrete failures, in rough order of how often they occur: a bare symbol name
   in the opening sentence; a formula before any words; a term this repo defined
   in another spec used as though it were common usage; a first sentence that
   needs a followed link to parse; an opening that describes a *change* ("the
   original implementation ran…", "there is no facility to…") instead of what the
   thing is; and the quiet one — a paragraph that is entirely true, entirely
   precise, and never says what the thing is **for**.

   Quote the opening in the finding and propose a replacement first sentence.
   It is the fix that compounds most: it is what every future reader hits first,
   including the next audit.

   **Recommend landing these one spec per PR, and say so in the finding.** The
   replacement you propose is written from the spec, and the spec is what is
   under suspicion — only the code settles whether your sentence is true. That
   makes an opening the most expensive place in a spec to be confidently wrong:
   it is the claim a reader accepts before they have anything to check it
   against, and a plausible-sounding one survives review easily. Writing a good
   one takes a single subject held in mind at a time — what the thing is, which
   property is the defining one rather than an incidental one, and which of the
   surrounding claims are consequences rather than the point — and then a human
   who knows that subject reading it as a claim about the code rather than as
   prose. Neither survives a batch: a reviewer given thirty openings at once
   reads for fluency and passes them, and the same reviewer given one asks
   whether it is true. However cheap each individual edit looks, do **not**
   recommend "one PR, no other content" for a run of these — that framing is
   what produces the batch.
2. **A reader cannot find out what to call.** Usually this means a `specs/core/`
   spec carries no Rust types and signatures at all, or buries them under a
   derivation — the most common shortfall in the corpus. The requirement is the
   reader's, not the format's: someone who wants to *use* this should not have to
   read the maths first. A spec that conveys the interface in prose, in an entry
   table, or as a set of flags has met it. A spec that legitimately teaches
   before it declares — a numerical hazard you cannot state an API against until
   the reader knows it exists — has met it too; check that the teaching is
   actually load-bearing rather than habit.
3. **An interface with no rationale and no usage.** Signatures alone are
   recoverable from the code and drift the moment it changes. What earns the
   section is *why it is shaped this way* — why these arguments, why one struct
   back instead of three returns, what the alternative would have cost — plus the
   shortest real call. An interface section that is only a code block is a
   transcription; say so.
4. **Implementation notes that transcribe the code.** The test: would the sentence
   need editing after a behaviour-preserving refactor? Then it is describing the
   body rather than the design. Notes should carry what the code cannot — a
   cross-function invariant, why this loop order, a numerical hazard and the
   formula chosen to dodge it, which primitive is the single source of truth.
5. **Work-order residue.** Imperative construction language ("new module X",
   "declare `pub mod` in `lib.rs`"), or sections that only make sense to someone
   who was in the room: *Prior state (before this change)*, *Implementation plan*,
   *Phase 2*, *Consumers & migration*. A standing spec is present-tense. Recommend
   converting or deleting, and check whether *Open questions* entries are still
   open — a settled one reads as live.

6. **A format spec that does not stand alone.** This one applies to
   `specs/formats/` only, and there it is as absolute as failure 1. A file
   format outlives any one implementation, so its spec must let another tool
   read and write a conforming file, and let a reader say what every byte means,
   without this repository. `specs/TEMPLATE.md` ("File format specs stand
   alone") states the standard; the failures are:

   - **Deferred meaning.** A sentence that needs a followed link into
     `specs/core/`, `specs/gui/` or `specs/cli/` to say what a field, flag or
     value means ("see the bundle-adjustment spec for what the kernel does with
     them"). Background links a reader might want *after* understanding the
     format are fine; a link that carries the definition is the finding.
   - **Operations where meaning belongs.** A field defined by what this
     library's code does to it ("the solve holds the distance") rather than by
     what the stored value asserts and what a consumer must preserve. The test:
     would the sentence be false for a different tool reading the same file?
   - **Implementation names in the format proper.** A function, type, module,
     binding or keyword name of this library, or "this tool writes", inside a
     section that defines the format. The actors are the writer, a reader, a
     verifier, a consumer. Names belong in a single **Implementations** section,
     and a repo path link anywhere else is a hit.
   - **Unnamed enumerations.** A per-element code column with no legend in the
     file, or a per-file enumeration stored as a number.
   - **Versioning gaps.** Versions not presented as
     `specs/formats/format-versions.md` § "How a format spec presents its
     versions" says: no Format versions section or no Version History, an
     entry that some version still read lacks with no introducing-version
     tag, a version still read with no "Version N → Version N+1"
     subsection, or a tag or subsection kept for a version no longer read.

   Quote the sentence and say which of the four actors should replace the name,
   or where the definition should be restated. When a format spec's only
   account of a field is a link, the fix is to write the definition into the
   format spec, not to shorten the link.

7. **Mannered prose.** This applies to every spec. A spec is written in plain
   language: no metaphors or idioms where a straightforward literal phrase says
   the same thing clearly. The test: can the sentence be rewritten in literal
   terms without losing anything? If so, the figure of speech was decoration,
   and a reader has to translate it back before they can check it against the
   code. "The kernel walks the sighting onto a neighbouring feature" has a
   literal version ("the localizer moves the keypoint to a neighbouring
   feature"), and the literal one is the finding's proposed replacement. Quote
   the sentence and give the replacement. An established technical term that
   happens to be figurative (a *seed*, a *forest*, a *track*) is vocabulary,
   not a finding; `specs/GLOSSARY.md` is where the settled terms are listed.

Weigh these by how much a reader is misled, not by how far the spec is from the
template. A spec whose interface section is missing but whose theory is exact is
in better shape than one that fills every heading with prose that no longer
matches the code.

### Gesture sentences in `specs/gui/`, against the interaction rules

Every viewer gesture follows the rules G1 to G13 in
[`specs/gui/interaction-rules.md`](../../specs/gui/interaction-rules.md)
(STANDARDS.md § "A viewer gesture follows the interaction rules"), and a
panel's spec cites the rule a gesture follows rather than restating it. So for
each sampled spec under `specs/gui/`, list its gesture sentences (what a
click, a double-click, a right-click, a hover, a press on a mark or a modifier
click on a list row does) and compare each with the rules as well as with the
code:

- **A gesture the rules do not allow**, described as the panel's design (a
  click that also moves the 3D view, a right-click on a row that selects it, a
  raise that covers the panel the gesture was made in), is a finding against
  the code, citing the rule. Per STANDARDS.md § "Direction of a fix", the fix
  changes the gesture; the spec sentence is corrected with it.
- **A rule restated in other words** (the reveal's margin, the turn-then-pan
  move, the no-toggle-off click) is a finding even when it agrees with the
  rule today, since it is a second copy that drifts: replace it with the rule's
  number and keep only what the rule leaves to the panel.
- **A citation that does not hold**: a spec that cites a rule for a gesture
  the code does something else for. Read the code before deciding which side is
  wrong.

A gesture already listed as a finding of an open
`reports/*-gui-interaction-audit.md` is not reported again; note it as known.

## How to work

1. Build once. Before any subagent starts, the coordinating session runs
   `pixi install -e test` and `pixi run -e test maturin develop --release`,
   and confirms that `pixi run -e test sfm version` answers. Every subagent's
   brief says that this build exists, that the subagent does not rebuild it,
   and that each `pixi run` names `-e test`: a run in an environment that is
   not installed yet installs it, which builds the extension again.
2. Run the mechanical checks below. They cover every spec and cost almost no
   context, and their output both seeds the sample and becomes the report's
   corpus-wide section. When subagents run them, they are the first batch
   (step 5).
3. Choose the sample, per "Choosing the sample" above. Record the seed.
4. List every significant code surface (each CLI command, each crate, each major module, each file format) and mark which have a spec. This is a table, not prose.
5. For each **sampled** spec, read it, then read the implementing code, and run each behavioural finding as "Running a finding" below says. Dispatch `Agent` subagents — one per spec, or one per small group — so the main context stays clean; each returns a structured summary in the report's per-spec shape. This is what keeps a ten-spec run affordable, so do it even when the sample is small. Run them in batches of about four, and start the next batch when the last has returned, not the whole sample at once: the readers share one checkout and one build. Give each subagent with a `specs/gui/` spec `specs/gui/interaction-rules.md` as well, for the gesture check above.
6. After each batch, run the claims its readers handed back because they need a Rust compile, one at a time.
7. Consolidate into a single report.

### Running a finding

A behavioural finding says what the code does: a command accepts or rejects an
option, a summary prints a value, a reader accepts a malformed file, a spec's
example call does not compile. Reading the code is how such a finding is
found, and running it is how it is confirmed. Run it before reporting it:

- **A CLI claim:** run the command on a copy of a `test-data/images/` dataset.
  Copy the whole dataset directory, with its `.sfm-workspace.json`, so the
  copy is its own workspace.
- **A binding or core claim:** a throwaway Python call against the built
  extension, or a throwaway Rust test or program.
- **A spec's example call:** compile it.

The finding quotes the command and the output observed. A finding that could
not be run is still reported, labelled "read only, not run" with the reason. A
measured figure in a spec (a time, a count, an error in pixels) that the run
did not take again is named in the spec's section as not re-measured. A
finding about text alone (a stale sentence, an opening paragraph, a listing
that lags the code's signature) needs no run.

Each reader works in a temporary directory of its own (`mktemp -d`), which
holds its dataset copies, scripts and output. Nothing is run inside
`test-data`, and never `sfm sift`, a solve or an op that reads the SIFT index
there: the marker would put the output in `test-data` (`AGENTS.md`).

What a reader may run while other readers run:

- **Allowed:** `pixi run -e test sfm …` and `pixi run -e test python …`
  against its own copies, and a single pytest module (`pixi run -e test
  pytest tests/test_xxx.py`). These only read the checkout and the built
  extension. `pixi run` is started in the checkout, where `pixi.toml` is,
  and is given the paths of the copies.
- **Not allowed:** anything that compiles Rust: `cargo build`, `cargo check`,
  `cargo test`, `cargo doc`, `maturin develop`. All of these write the shared
  `target/` directory, where two builds at once wait on each other's lock and
  `maturin develop` replaces the extension the other readers are running. A
  `CARGO_TARGET_DIR` per reader would avoid that, but each one is a full build
  of the workspace, in time and in disk space, so it is not used.

A reader hands a claim that needs a Rust compile back to the coordinating
session, with the exact program or test text and the result it expects. The
coordinator runs these one at a time after the batch (step 6): it puts the
text in a throwaway file, such as an `examples/` or `tests/` file of the crate
concerned, runs only that file, with `pixi run -e test cargo test -p <crate>
--test <name>` or `pixi run -e test cargo run -p <crate> --example <name>`,
and removes the file. Both build the debug profile, which `maturin develop
--release` did not, so the first of these takes a full debug build of that
crate and its dependencies.

Before the report is committed, every throwaway file is removed from the
checkout and `git status` shows none of them.

### Mechanical checks

Run these across the whole tree before reading anything, and cite the numbers.
Each one narrows 131 specs to a handful worth close attention.

1. **Documented defaults vs actual defaults.** Parse parameter tables
   (`| `name` | `value` | …`) out of every spec and defaults out of the code —
   `#[pyo3(signature = (…))]`, `impl Default`, Click `default=`. Diff them.
   Normalize numeric spellings (`0.9` / `0.90`) and expect false positives from
   table parsing, so verify each hit against the code before reporting it. Real
   hits are behavioural drift and belong in **Top priorities**.

   Two blind spots this check has had, both of which hid real drift — close them:
   **key on (spec → owning command → parameter), not on the bare parameter
   name**, or a name several commands share is acquitted as soon as any one of
   them matches; and **read declared defaults out of fenced code too**, not only
   out of tables, since a value stated in a ` ```rust ` block or a signature is
   invisible to a table scan.
2. **Duplicate prose between a spec and its implementing code.** Normalize long
   lines (lowercase, strip markup) from every spec and every doc comment, bucket
   them, and report file pairs sharing many. A spec↔code pair sharing dozens of
   lines is either a doc comment re-deriving the spec or a spec embedding the
   code — both are findings above, and this says which specs to open first.
3. **Spec shape.** Per `specs/core/` spec: does it have a ` ```rust ` interface
   block; how far through the document is it; does it carry a usage example in
   any language; how many lines sit inside code fences. This produces a
   **shortlist to read, not a verdict** — a spec with no ` ```rust ` block may be
   conveying its interface some other way, and the scan cannot tell. Confirm each
   hit against failure 2 before reporting it. Also grep for work-order residue:
   headings matching *prior state | implementation plan | phase N | step N |
   migration*, and imperative construction language in the body.
4. **Opening paragraphs.** Extract the first prose paragraph of every spec — the
   text between the title and the second heading — into one list and read it as a
   list. Failures are far more obvious in bulk than in place, and the whole
   corpus fits on a couple of screens. Flag mechanically first: a backticked
   identifier or `::` in the opening *sentence*, a link inside it, an opening
   character that is a formula or a symbol. Then read the rest for the failure no
   grep finds — precise, true, and never says what the thing is for.
5. **Coverage both ways.** Which specs are never cited from code, and which code
   surfaces cite no spec. Feeds the existing **Code without specs** section.
   When counting links, count them as `tests/test_spec_links.py` does: a link
   in fenced code or an HTML comment is not one, since GitHub does not render it.
6. **Format-spec independence.** Over `specs/formats/*.md` only, and every run,
   because the corpus is small enough to cover whole: list every outbound link
   to `../core/`, `../gui/`, `../cli/`, `../../crates/` or `../../src/`, and
   every hit for a library identifier or actor in the format proper -- `::`,
   `fn `, `pub `, `_sfmr(`, `sfmtool._sfmtool`, `sfmtool.fileio`, "the kernel", "the solve",
   "this tool", "the binding" -- outside a heading named *Implementations*.
   Each hit is a lead into failure 6: read the sentence and decide whether it
   carries a definition (a finding), names an implementation where the format
   is being defined (a finding), or is background a reader can skip (not one).
   Report the per-file counts even when every hit is acquitted, so the next run
   can see the trend. **Every format spec with a hit joins the sample**, on top
   of the budget, since the deep read is what settles it.

An `audit-hygiene` run may hand you file pairs from its own duplicate scan; treat
those as leads into check 2, already narrowed.

## Report format

Open with a **Sample** block, so a reader knows what this run did and did not
look at — a bounded report is only trustworthy if its bounds are stated:

```
**Sample:** N of M specs read against their code. Seed `<seed>`; pool was
<never-audited | full corpus> (P candidates). Included regardless of the draw:
<specs with mechanical hits, and why>. Corpus-wide mechanical checks below cover
all M. Behavioural findings: R run, K read only and not run.
```

Then the corpus-wide **Mechanical findings** section: the defaults diff, the
spec↔code duplicate-prose pairs, the shape scan, the coverage counts, and the
format-independence table (one row per `specs/formats/` file: outbound links,
identifier hits, verdict). This is
tables and numbers, and it is the part that scales — every spec appears here even
though only N were read.

Then one section per **sampled** spec, in this shape:

```
### <spec path>
**Summary:** <2-3 sentence description of what the spec covers>
**Implementing code:** <file paths, ideally with key symbols>
**Inconsistencies:**
  - <concrete divergence between spec and code>
    Observed: `<command run>` → <output observed>
    (or "Read only, not run: <reason>"; neither line for a finding about text alone)
**Not re-measured:** <measured figures in the spec this run did not take again — or "none">
**Third copies:** <doc comments re-deriving this spec's argument, with line
  counts and which copy should shrink — or "none">
**Recommendation:** <update spec | update code | discuss> with one-line justification
**Unclear / incorrect / suspicious:** <anything that doesn't make sense, is ambiguous, or is wrong>
```

When the code breaks a standard in `specs/STANDARDS.md` or another rule in
`AGENTS.md`, the Recommendation is **update code**, and it names the standard
by its heading. It is never a spec edit that describes the breach, such as a
panic on bad input, a module that is "the exception" to a rule, or a Python
wrapper over a binding.

Then a **Code without specs** section. Lead with a one-line-per-surface table
(surface | user-facing? | spec) covering everything, then expand only the entries
worth arguing about:

```
### <code surface: path or CLI command>
**What it does:** <2-3 sentence description>
**Why it matters:** <user-facing | internal-but-load-bearing | small utility>
**Recommendation:** <write a spec at specs/... | add a note to existing spec X | acceptable as unspecced>
```

End the report with a **Top priorities** section listing the 3–5 most important fixes across both divergences and missing specs. Each item names its findings briefly and links the sections that hold them rather than restating them, and carries no status line: a fix records its status under the finding (`AGENTS.md` § "Quality reports").

Keep the whole report under ~800 lines. If it is running longer, the fix is a
smaller sample or terser per-spec sections — not dropping the mechanical section,
which is the cheap part and the part that covers everything.

## Saving the report

Write the full report to `reports/<date>-spec-audit.md`, where `<date>` is
today's date in `YYYY-MM-DD` form (get it with `date +%F`). Create the
`reports/` directory if it doesn't exist. Each run is a dated snapshot — do not
overwrite a prior day's report. After saving, tell the user the path and give a
short summary of the Top priorities in the conversation; don't paste the whole
report back.

Because each run reads a different sample, a spec-audit report does **not**
supersede its predecessor the way a hygiene snapshot does — the older one still
holds the only reading of the specs this run skipped. Retire an old spec audit
only when its findings are resolved or its specs have since been re-read, per the
retirement rules in `AGENTS.md`. Keep the `### <spec path>` heading format
exactly: the sampler greps prior reports for it to know what has been covered.

Fold in the findings files. The findings under `## Spec` in each
`reports/*-findings-*.md` file, which changes wrote for what they found
outside their scope (`skills/implement-change/SKILL.md` § "Findings outside
the change"), go into the new report: each still-open one (no status line,
or `Partially done`, `Not done` or `Needs decision`), with its status lines,
in a section headed `## Carried from findings files`, before Top priorities,
under its bold title and not under a `### <spec path>` heading, since its
spec was not read this run. A finding whose spec is in this run's sample is
instead checked with that spec and reported under its heading. Then remove the `## Spec` section from the
findings file, open and resolved findings alike, and delete the file when it
holds no other findings section. When a spec or another file links a findings
file that the fold deletes, point that link at the new report in the same
commit, since `tests/test_spec_links.py` fails on a link to a missing file.
These edits go in the commit that adds the new report.

## Guidelines

- Inconsistencies must be concrete — cite line numbers or symbol names, not vague "the spec is out of date."
- Read [`specs/STANDARDS.md`](../../specs/STANDARDS.md) before judging a
  divergence. A spec that disagrees with the code is not settled by making the
  spec describe the code: where the code breaks a standard, recommend **update
  code** and name the standard (STANDARDS.md § "Direction of a fix"). Recommend
  **update spec** only where the code is right and the text is wrong.
- Rank a divergence by what a reader would *do* differently believing it. A wrong
  default in a parameter table outranks a paragraph of stale narrative, however
  much longer the paragraph is.
- Three copies of a design will not stay in agreement by intention. Where a fix is
  available that removes a copy or ties two together mechanically — a doc comment
  cut back to contract-plus-link, a spec table generated from or asserted against
  the code — prefer it to re-syncing the prose by hand.
- If a spec has no implementing code yet (forward-looking spec), say so explicitly rather than flagging it as missing.
- Never imply the sample was the corpus. Say "N of M read" wherever it could be
  misread, and never write that a spec is consistent because it was not sampled —
  the mechanical checks acquit a spec, the sample's silence does not.
- If code exists with no spec, note it under a **Code without specs** section at the end.
- The audit changes nothing in the repository but its report and the
  findings-file fold, with the link edits the fold needs ("Saving the
  report"). It runs code to observe it, and commits no spec, code or test
  change: a throwaway program or test lives under a temporary directory or is
  removed after its run.
- Never report a behavioural finding as observed when it was only read. The
  label "read only, not run" is part of the finding.
