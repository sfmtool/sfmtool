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

### The paths that run an op by its id take every resource for photographs

- **Location:** `crates/sfm-explorer/src/state/edits/run_op.rs`,
  `operation_of`; `crates/sfmtool-py/src/ops.rs`, `run_op` and `op_info`.
- **Problem:** both paths were written when photographs were the one
  resource. `operation_of` refuses an op whose `DynOp::reads()` is not
  `OpReads::NONE`, so with the SIFT index in `OpReads` it would refuse an op
  that reads the index and no photograph with "The operation reads
  photographs, which the viewer does not give it yet.", which is false of
  it. `run_op`, behind `sfmtool.ops.run` and `sfm xform`, looks only at
  `reads().photographs` and builds a context with the photographs or with
  nothing, so the run of an op that reads the index would end in
  `OpError::MissingResource` naming the SIFT index, raised as a `ValueError`
  that is not an `OpRefusedError`, and for an op that reads photographs too
  only after they are read. `op_info` would give an op that reads only the
  index an empty `reads`, which its docstring and
  [`specs/ops.md`](../specs/ops.md) say is an op that reads nothing. Both
  paths also go by the declaration and not by `DynOp::run_reads`: for an op
  that holds its photographs in an `Option`, at settings whose run reads
  none, `operation_of` would refuse the op and `run_op` would read
  photographs that the run does not take. No registered op reads the index
  or overrides `run_reads`, so nothing is wrong today and no standard in
  [`specs/STANDARDS.md`](../specs/STANDARDS.md) is broken; the first op that
  does either meets this.
- **Proposed fix:** name the resource in `operation_of`'s refusal from the
  `OpReads` (`sift_index` as well as `photographs`), have `run_op` prepare
  the index or refuse an op that reads it before any photograph is read, add
  `sift_index` to `op_info`'s `reads` and to the spec's sentence on it, and
  decide whether these paths ask `run_reads` at the params.
- **Effort:** S. **Risk:** low.

> _Status (2026-12-24): **Partially done** — `run_op` goes by
> `DynOp::run_reads` at the params and prepares the SIFT index from the
> index file the caller names (`sift_index_file`), before any photograph is
> read, and `op_info`'s `reads` has `sift_index`; `specs/ops.md` says so.
> `operation_of` in the viewer's `run_op.rs` is unchanged, branch
> `expand-track-views-sift-index`._
>
> _Status (2026-12-25): **Done** — the viewer's `op_job` goes by
> `DynOp::run_reads` at the params and prepares the photographs and the SIFT
> index the node holds open, and `operation_of` refuses an op only by its
> ports, branch `op-run-viewer-photographs-b`._

### Rustdoc links into `sfmtool_core` have no page as their target

- **Location:** the pages `pixi run doc` writes under `target/doc/`. In
  `sfmtool-ops`, the links at `crates/sfmtool-ops/src/context.rs`
  (`search_descriptors`, in `SiftIndex::Present`'s doc),
  `crates/sfmtool-ops/src/expand.rs` (`ExpandedTrack::index`) and
  `crates/sfmtool-ops/src/refine.rs` (`RefinedNormal::index`).
- **Problem:** `pixi run doc` passes with no warning, and the three links
  come out as `<a href="sfmtool_core::bench::search_descriptors">` and the
  like: the Rust path as the address, which opens no page. A type of
  `sfmtool_core` in a signature, such as `SiftIndexSource` in
  `SiftIndex::Present`, is plain text with no link. No page under
  `target/doc/sfmtool_ops/` or `target/doc/sfm_explorer/` has a link into
  `sfmtool_core/`, while 29 pages of `sfmtool_ops` link into
  `sfmtool_params/`, and links inside one crate resolve. The two links in
  `expand.rs` and `refine.rs` are on `main`, so the condition is older than
  this branch. The cause is not confirmed.
  [Rustdoc builds without warnings](../specs/STANDARDS.md#rustdoc-builds-without-warnings)
  exists so that a link that stops resolving is noticed, and these are not.
- **Proposed fix:** find why rustdoc does not know where `sfmtool_core`'s
  pages are when it documents the crates that depend on it, and fix that,
  so the links and signatures resolve. Then check the other crates' pages
  for addresses that are Rust paths.
- **Effort:** S to M, depending on the cause. **Risk:** low.
