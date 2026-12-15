# Findings: draft-sfmr-clusters

Findings made while revising `specs/drafts/hand-driven-reconstruction.md` to
keep hand-made clusters in the `.sfmr`, on branch `draft-sfmr-clusters`,
outside that change.

## Specs

**The hand-driven reconstruction draft calls a cluster-patches file a "clusters file", which the glossary lists as a word not to use for it**
- Location: `specs/GLOSSARY.md`, the **cluster patches** (the file) row, whose
  "Not" column lists `clusters file`; `specs/drafts/hand-driven-reconstruction.md`
  § "2. A reconstruction's clusters file" and every later use, and
  `specs/drafts/file-browser.md`, which takes the term from it.
- Problem: the glossary reserves "clusters file" for a `.matches` file with a
  clusters section and no refinement, and says such a file reads stale as a
  node's cluster patches. The draft names a node's chosen cluster-patches
  `.matches` file, which has the refinement, its **clusters file**, and its
  *Load Clusters File...*, *Unload Clusters File* and Scene tree row follow
  that name. A glossary entry outranks the draft's usage, so either the draft
  takes another name or the glossary is amended with the argument for it.
  The term predates this branch; the branch uses it more.
- Proposed fix: decide the name, then amend the glossary entry or rename the
  term through both drafts before either is converted to a standing spec.
- Effort: small.
- Risk: low; drafts only.
