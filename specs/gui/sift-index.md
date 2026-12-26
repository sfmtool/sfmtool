# The SIFT Index

A reconstruction's **SIFT index** is one file holding every SIFT descriptor its
photographs contain, arranged so that "which other photographs contain this
patch" can be answered in milliseconds rather than by comparing the patch
against every descriptor of the capture in turn. The viewer builds one on
request, keeps it open beside the reconstruction it belongs to, and queries it
when a person asks a track on the bench to find the images it is missing. It is
a `.kdf` file -- a randomized k-d tree forest
([`../core/features/randomized-kdtree-forest.md`](../core/features/randomized-kdtree-forest.md))
-- written next to the `.sfmr` it indexes. It is one of the node's two **search
files**, built together with the other, the cluster patches made from it, by
one operation ([index-files.md](index-files.md)); this spec is the index's
half of that pair.

The index is a fact about a **reconstruction**, not about a panel or a
workspace: every track on a node's bench queries the same forest, a match it
returns names an image by its position in the index's own image table, and the
candidate that match becomes names an image by its position in the
reconstruction's. A query takes the one to the other by the image's name
(§ "Rows and images"). The index still has to be one of this reconstruction's
images, which is what makes "is this index still an index of this
reconstruction" a question the viewer has to be able to answer at any moment,
and the reason a node carries one index rather than a workspace carrying one.

## Where the file lives

The index of `<dir>/<stem>.sfmr` is `<dir>/<stem>-sift-index.kdf`. It is the
reconstruction file's sibling and takes its name from it, so two
reconstructions saved in one directory have two indexes, and a reconstruction
whose images span several image directories has one index in one obvious place.

A node with no path on disk -- a value built in memory and never saved, which
only a test makes -- has nowhere to put one. Demo data has a path, its
`demo.sfmr` in a temporary workspace, so its index files are written there and
deleted with it. Every entry that would build its index files is greyed
with *"Save ‹label› first: the index files are written beside the .sfmr
file."*

A reconstruction saved under a new name leaves its index behind under the old
one. *Open...* on the SIFT Index row adopts it, and it reads as current if it
still is.

## none, current, stale

An open index is in one of two states, and a node with no index is in a third.

| State | Meaning | A bench search |
|-------|---------|----------------|
| `none` | No file at the node's index path, and none opened by hand. | Refused; the entry offers the build |
| `current` | The index is over exactly this node's images, in this node's order, from the `.sift` files that are on disk now. | Runs |
| `stale` | Anything else. | Refused; the entry offers the rebuild |

The index is current when all of these hold, and stale naming the first that
does not:

1. The index's image table has as many rows as the node has images.
2. Row `i` of the index names the node's image `i`.
3. For every image, the `.sift` content hash the index recorded equals the
   content hash of the `.sift` file the node resolves for that image now. An
   image with no `.sift` file matches a row that recorded none.

**Every discrepancy is stale, an index over a superset of the node's images
included.** A forest query returns its nearest descriptors across the whole
corpus. Hits from images the node no longer has would be dropped after the
fact, and they would already have taken the places of hits from images it does
have, so the answer differs from the one an index over the node's own images
gives. There is no partial state for the same reason in the other direction: an
index missing some images answers a different question than the one asked.

The third test reads the content hash from each `.sift` file's metadata and
decodes no feature. It compares against the file **on disk** and not against
hashes held in the reconstruction, for two reasons: an `embedded_patches`
reconstruction carries image hashes and no `.sift` hashes, and a search reads
its query keypoints from the `.sift` on disk, so the file on disk is the thing
the index has to agree with.

A stale index **stays open and stays named**, so a person sees what is there
and why it will not do. *Open...* on a file that is stale for this node opens it
in that state and says so in the Action Log, rather than refusing.

A file that does not open at all is not a fourth state: the node reads `none`,
and the Action Log carries one row saying which file it was and what the format
reader said about it. The commonest reason is a `.kdf` written to an earlier
version of the format, whose refusal names the remedy, and `none` is already the
state whose entry offers to build one — so the row a person reads and the entry
they reach for agree.

### When the question is asked

The state is derived when an index is opened or built, and again when a version
lands on the node whose image set, or whose workspace definition's
`feature_prefix_dir`, differs from the one it was derived against. It is held
per node and **never computed per frame**: a version that moves geometry, poses
or the bench leaves the corpus's claim about the node exactly as true as it
was, and only one that adds, removes, renames or reorders an image, or moves
where its `.sift` files are (the switch *Build SIFT Files* makes, and its undo
and redo), can change the answer.

It is **not** re-derived when a `.sift` file changes on disk under a running
viewer, except after a *Build SIFT Files* lands
([index-files.md](index-files.md) § "Building the .sift files"). Otherwise
*Rebuild Index Files* and re-opening the file are the two ways to ask again.

Whenever the index's state or identity changes -- it is opened, built, closed,
or re-derived -- the cluster patches are judged again against it, because they
are only as current as the index they were made from
([index-files.md](index-files.md) § "When the cluster patches are stale").

## Rows and images

What an index finds in an image is named by the **row** that image has in the
index's image table, and a track or a cluster names it by its index in the
reconstruction. `SiftIndexRows`, in core's
[bench/sift_index.rs](../../crates/sfmtool-core/src/bench/sift_index.rs), says
which row is which image, both ways. It is made by image name, once, where the
index is opened for the reconstruction, and whatever reads the index goes
through it.

```rust
pub struct SiftIndexRows { /* the image of each row, the row of each image */ }

impl SiftIndexRows {
    /// By name: `image_names` are the reconstruction's, in its order.
    pub fn new<S: AsRef<str>>(forest: &LazyKdForestU8, image_names: &[S]) -> Self;
    /// Row `i` as image `i`, for a caller that has no names to go by.
    pub fn in_order(forest: &LazyKdForestU8) -> Self;
    pub fn image(&self, row: u32) -> Option<u32>;
    pub fn row(&self, image: u32) -> Option<u32>;
}

let rows = SiftIndexRows::new(&forest, &names);
let index = SiftIndexSource { forest: &forest, rows: &rows, keypoints: &keypoints };
```

- **A row need not have an image.** What the index finds in a row whose image
  the reconstruction does not hold is left out.
- **An image need not have a row.** One with none is searched from as an image
  with no features is.
- **An index with a row for none of the images**, as one that records no image
  table has, is refused by the queries that count their inputs
  (`InputMismatch`, `SiftIndexImages`), as is one whose rows were matched to
  another number of images than the query is given.

Row `i` of a current index is image `i`, by the second test above, so for an
index the viewer or an op run queries the rows change nothing. The order of the
rows does affect a search's answer in two ways: images that match with equally
many inliers are listed in the order of their rows, and each image's fit draws
its samples from a seed that includes its row, so an index with the same
features in another order can give a slightly different warp.

The readers are `search_descriptors`, and through it the searches of Create
Track Here, Find Nearby Tracks and Expand All Track Views, and the build of the
cluster patches ([index-files.md](index-files.md) § "The phases"). The viewer
holds the rows beside the forest and makes them again when it judges the index
again; the build of the cluster patches makes its own, from the image names it was
started with, because it may run over an index the viewer does not hold yet. The
Python binding `sfmtool.bench.search_descriptors` is given a forest and no
reconstruction, so it has no names and uses `in_order`.

## The Scene tree row

Each reconstruction node carries a **Index Files** group last among its group
rows, after Points and after Patches where that row is present, and the **SIFT
Index** row is its first child, above the Cluster Patches row
([`scene-graph.md`](scene-graph.md) § "Tree rows",
[index-files.md](index-files.md) § "The Scene tree rows"). They are the one
part of a node that is files beside it rather than something the node holds.

```
      SIFT Index   1.2M descriptors          current
      SIFT Index   stale                     warning colour
      SIFT Index   none                      dimmed
```

- Hover text: the file that is open, then its descriptor and image counts, then
  -- when it is stale -- the sentence naming the first discrepancy (*"‹file›
  indexes 15 images and this reconstruction has 13."*, *"The features of
  ‹image› were extracted again after this index was built."*). With no index
  open it is *"No SIFT index file is there."* and, under it, *"A build writes
  ‹path›"*: the path alone would read as a file that is sitting there. A node
  with nowhere to put one has no path to name, so it gets the same *"Save
  ‹label› first"* sentence its menu entries are greyed with.
- The row selects nothing and has no children, and carries no eye: nothing here
  is drawn in the viewport. It follows the tree's other conventions -- fixed
  height, an explicit id, one click target across the row. **The row's texts are
  drawn non-interactive on top of that target**, as the reconstruction row's
  are: egui gives a bare label `Sense::click_and_drag()` so its text can be
  selected, and a label drawn after the row wins every pointer hit that lands on
  it, which leaves the name the one part of the row with no menu and no hover
  ([`scene-graph.md`](scene-graph.md) § "Tree rows").
- Its context menu carries *Build Index Files* (reading *Rebuild Index
  Files* when either index file is open), *Open...*, which opens a `.kdf`
  through a dialog that starts in the open index's directory, else the
  `.sfmr`'s ([index-files.md](index-files.md) § "The Scene tree rows"), and
  *Close Index Files* (live only when a index file is open). Each is greyed
  with its own sentence while the node is busy.
- While the build runs the row reads `building...`; progress and cancellation
  are the background task's own
  ([`background-tasks.md`](background-tasks.md)).

The reconstruction row's context menu carries *Build Index Files* (*Rebuild
Index Files* when either file is open) too, above *Convert to Embedded
Patches*, under the same gate. It is where a person looks first.

## The search entry

In Track View a row's context menu offers *Find matches by SIFT
query* when the node's index is current ([`track-view.md`](track-view.md)
§ "Row gestures"). When it is not, the entry itself is the remedy:

- `none`: the entry reads *Build Index Files* (or *Rebuild Index Files* when
  the cluster patches are open without an index) and starts the build.
- `stale`: the entry reads *Rebuild Index Files*, starts the build, and
  carries the staleness sentence as its hover text.

The label is the one every menu uses, `AppState::index_files_build_label`, so
the three places a build is offered never disagree on what it is called.
- When the build cannot start -- a busy node, no `.sift` files, no path on disk
  -- the entry is greyed with that refusal. The one for no `.sift` files ends
  naming *Build SIFT Files*, the entry above it, or why those cannot be built
  ([index-files.md](index-files.md) § "Naming the first missing step").

The build does **not** run the search when it finishes. A build over a large
capture takes long enough that the person has moved on, and a search that lands
candidates on a track unasked is a surprise.

## Opening on sight

The node's index path is looked at when the Scene tree draws a row, when the
Track View draws, and when the first item goes onto the node's bench, through
`AppState::refresh_index_files`, which looks for the cluster patches next.
Opening a `.kdf` decodes no tree and no descriptor block
([`../core/features/lazy-kdforest-query.md`](../core/features/lazy-kdforest-query.md)),
so looking costs a stat and a read of the header, the image table and the row
map, and a session finds what the last one
built. The look is remembered per node, including the miss, so a reconstruction
with no index beside it is not stat-ed once a frame.

**Nothing is built behind the person's back.** An index that is not there is the
ordinary state of a reconstruction, and the row says `none` rather than refusing
anything. The row the lazy open writes is attributed to the **viewer** rather
than to whoever was acting: nobody asked for it, and it lands in the middle of
the step that set it off, so attributing it to that step's actor would make it
the last row the step wrote -- and a wire reply that reports the step's own
sentence would report this one instead
([`action-log.md`](action-log.md)).

## Building one

The index is the first half of the index-files build
([index-files.md](index-files.md) § "Building them"), a background task over
every `.sift` file the node's images resolve to, reporting the phases `read
descriptors`, `build forest` and `write index`, with `count features` and `read
features` under the first of them. It writes the node's index path, replacing
what is there, and opens what it wrote. A build keeps a current index at the
node's own path instead of building it again when the cluster patches are the
file that is missing or out of date; the rest of this section is what happens
when it does build one.

**All three phases report, and all three stop.** The three are a sixteenth, nine
sixteenths and six sixteenths of the index's share of the build, which is what
both a 370-image and a
4054-image capture divide into to within a sixteenth, and each moves the bar
within its own share: the read per image, the forest per leaf placed across its
trees, and the write per batch of blocks weighted by where the write's own time
goes ([`../formats/kdf-file-format.md`](../formats/kdf-file-format.md)).
Per leaf rather than per tree, because the trees are built in parallel and four
of them are four steps that all land at the end. The same three places are where
the build reads the cancel flag, so *Cancel* stops it within a block rather than
at the end of a phase ([`background-tasks.md`](background-tasks.md)).

**The files are read in parallel, in two passes, and the corpus is built
exactly once.** A `.sift` read is an open, a seek and a zstd expand with nothing
shared between two of them, so the files go onto the same pool the forest build
and the write use; on a 4054-image, 40.6M-descriptor capture that is 4.4 seconds
of reading rather than 22. What the workers cannot do is append, because a
corpus row's place is its image's place: the first pass therefore reads each
file's metadata, which says how many features it holds without expanding one,
and the counts give every image the offset of its own stretch of the corpus. The
second pass expands straight into that stretch, so the files come back in
whatever order the workers finish and every row still lands where image order
puts it. **Sizing the buffer once is also what keeps the peak down**: 40.6M
descriptors are 5.2 GB, and a buffer grown by appending holds the old and the
new copy at every doubling. Only the descriptors, the keypoint centres, the
affine shapes and the content hashes are expanded -- the thumbnail every `.sift`
also carries is left compressed, which takes a sixth off the read before any of
it is parallel
([`../formats/sift-file-format.md`](../formats/sift-file-format.md)).

The cancel flag is read in front of each file in both passes, so a stopping
build finishes at most one file per worker and hands back nothing. A file that
cannot be read fails the build naming it, and when several cannot, the one named
is the first in **image** order rather than the first a worker reached, so the
same capture fails the same way twice. The corpus buffer is let go of as soon as
the forest holds its own copy, which is before the write, the longest of the
three stages.

**A build writes straight at the index path and replaces what is there.** The
writer is asked for that replacement by name
([`../core/features/lazy-kdforest-query.md`](../core/features/lazy-kdforest-query.md)):
a rebuild is the person asking for *this* index rather than for a second one.
The archive still goes into the writer's own temporary sibling in the target's
directory and is renamed over the target once it is whole, which makes the last
step a rename rather than a copy across filesystems, and until that instant the
index that is open stays exactly as it was. So a rebuild that is cancelled ten
seconds in, or that fails on its last block, leaves the working index standing
rather than replacing it with nothing, and leaves nothing of its own beside it.
The viewer keeps no temporary name of its own: a second layer of it would put
two files where the writer already guarantees one.

The corpus it writes carries **one image-table row per image of the node**, in
the node's own order, including images with no `.sift` file -- an image with no
features contributes no descriptor and still takes its row, which is what keeps
a corpus image index and a node image index the same number. Each row records
the image's feature tool hash and `.sift` content hash, read off the very
archive the descriptors came out of, so an index built here and untouched since
reads as current; a row for an image with no `.sift` file records zeros.

**A build writes at the node's own index path and nowhere else.** A second
index under a name of its own is made outside the viewer and adopted with
*Open...*; the build is the one that makes the pair a search reads, and the
pair is found by its names.

**The path is spelled in one convention.** A `.sfmr` path the session was handed
can be spelled with either separator, and a name joined onto it comes out as
`…\runs/demo-sift-index.kdf`: it opens, and it reads in the row, the reply and
the log as two conventions arguing. The index path is rebuilt from its
components where it is formed, and so is a path named to *Open...* or to
`open_index_files`, which a native dialog or a wire caller can spell either
way, so what the tree, the wire and the Action Log say is the platform's own
spelling throughout, and one file has one spelling however it was opened.

Neither building nor opening nor closing is a version. An index is a file beside
the `.sfmr` and a handle on it; the reconstruction and the bench are untouched,
so there is nothing for Undo to take back, and what each writes is one Action Log
row of kind `Bench`. The build's row names both files it wrote.

## The interface

The index lives in
[sift_index.rs](../../crates/sfm-explorer/src/sift_index.rs), one open forest
per loaded node on `AppState`; what it shares with the cluster patches -- the
state word, the build, the open and the close of the pair -- is in
[index_files.rs](../../crates/sfm-explorer/src/index_files.rs). Where the
index of a `.sfmr` is and the three tests that say whether it is current are
`sift_index_path` and `sift_index_staleness` in core's
[bench/sift_index.rs](../../crates/sfmtool-core/src/bench/sift_index.rs),
which `sfmtool.ops.run` and `sfm xform` also go by when a run of an op reads
the index ([../ops.md](../ops.md#the-surfaces)). The Scene
tree's rows and their menus are in
[scene_graph/](../../crates/sfm-explorer/src/scene_graph/), the search entry in
[track_view/body/table.rs](../../crates/sfm-explorer/src/track_view/body/table.rs), and
the wire in [mcp/bench.rs](../../crates/sfm-explorer/src/mcp/bench.rs).

```rust
/// One node's open SIFT index, and what the node makes of it.
pub(crate) struct SiftIndex {
    pub(crate) path: PathBuf,
    pub(crate) forest: Arc<LazyKdForestU8>,
    pub(crate) rows: Arc<SiftIndexRows>,
    pub(crate) images: usize,
    /* the staleness verdict, and what it was derived against */
}

impl SiftIndex {
    pub(crate) fn feature_count(&self) -> usize;
    pub(crate) fn stale_reason(&self) -> Option<&str>;
    /// The forest and its rows, as a job takes them to its worker.
    pub(crate) fn handle(&self) -> SiftIndexHandle;
}

/// In index_files.rs, shared with the cluster patches.
pub(crate) enum IndexFileState { None, Current, Stale }

/// Where `node`'s index goes: `<stem>-sift-index.kdf` beside its `.sfmr`.
pub(crate) fn index_path(node: &SceneNode) -> Option<PathBuf>;

/// The index half of the index-files build, and what it hands back.
pub(crate) struct BuildPlan { /* the path, the sources, the image names */ }
impl BuildPlan {
    pub(crate) fn of(node: &SceneNode) -> Result<Self, String>;
}
pub(crate) fn build_index(plan: BuildPlan, progress: &Progress<'_>)
    -> Result<BuiltIndex, Stopped>;

impl AppState {
    pub(crate) fn sift_index(&self, id: ReconId) -> Option<&SiftIndex>;
    pub(crate) fn sift_index_state(&self, id: ReconId) -> IndexFileState;
    pub(crate) fn sift_index_path(&self, id: ReconId) -> Option<PathBuf>;

    /// Open the node's index if nothing has looked yet, and re-derive the
    /// state when a version has moved the image set or the
    /// `feature_prefix_dir`. Called through
    /// `refresh_index_files`.
    pub(crate) fn refresh_sift_index(&mut self, id: ReconId);
    pub(crate) fn open_sift_index(&mut self, id: ReconId, path: PathBuf)
        -> Result<PathBuf, String>;

    /// Why a search cannot query this node's index, or `None` when it can.
    pub(crate) fn sift_index_search_refusal(&self, id: ReconId) -> Option<String>;
    /// Why there is no `.sift` file to index, which the build's gate asks,
    /// ending on what makes the `.sift` files.
    pub(crate) fn sift_sources_refusal(&self, id: ReconId) -> Option<String>;
    /// Whether any image has a `.sift` file where the node looks for it.
    pub(crate) fn has_sift_sources(&self, id: ReconId) -> bool;
}
```

The build, its refusal, the open and the close of both files are the pair's
and are in [index-files.md](index-files.md) § "The interface".

`refresh_index_files` is the one entry point a panel calls: the look and the
re-derivation are the same question asked at the same moments, and a caller that
had to remember both would eventually forget one. The staleness verdict is a
`String` held on the index rather than an error returned at open, because a
stale index is a thing the viewer goes on showing.

`sift_index_search_refusal` is the single gate a search passes: the greyed
entry, the step and the wire refusal are one sentence, so a caller that asks
anyway is told what the menu already said. With no index open it reads *"No
SIFT index is open."* and ends on the index files' remedy
([index-files.md](index-files.md) § "Naming the first missing step").

## The wire

`get_bench` reports the index under `index_files.sift_index`, and each node of
the `get_scene` reply carries the same `index_files` object
([`mcp-server.md`](mcp-server.md), [index-files.md](index-files.md) § "The
wire"):

```json
{
  "state": "current",
  "path": "/runs/demo-sift-index.kdf",
  "descriptors": 1204551,
  "images": 243,
  "stale_reason": null
}
```

`path` is the file that is open, or the node's own index path when none is, so
an agent can see where a build would put one; it is `null` on a node with no
path on disk. `descriptors` and `images` are `null` when nothing is open.

The index is opened, built and let go of by the index-files tools:
`open_index_files` with a `sift_index_path` adopts a `.kdf`,
`build_index_files` makes the index and the cluster patches on a worker
thread, and `close_index_files` lets go of both. None of them pushes a
version. `search_bench_track_descriptors` needs `state: "current"` and is
refused with the staleness sentence otherwise.

## Testing

[sift_index/tests.rs](../../crates/sfm-explorer/src/sift_index/tests.rs),
headless over a temporary directory holding a `.sfmr` path, a `.sift` file per
image, a photograph per image for the cluster-patches half of the build, and
real built index files. Covered: the index path being the `.sfmr`'s stem
beside it and spelled with one kind of separator; the refusal on a node with no
path on disk, and on one whose images have no `.sift` companion; a built index
reading as current over both an `embedded_patches` and a `sift_files` node; each
staleness cause producing its own sentence -- a row count, a name out of place,
a re-extracted `.sift`, one that appeared, one that vanished -- with a superset
index stale; a version that moves the image set re-deriving the state and the
rows and one that does not leaving the state alone; the look at an absent file
being silent and remembered; and closing letting go of the forest, leaving the file and
refusing the search. Two more drive the build directly, over a `Progress` that records
what it reports: the index half's fractions climbing past the read's share and
past the write's, so a bar that only moved through the read would fail; and a
cancelled rebuild leaving the index that is there byte for byte as it was, with
no temporary file beside it.

The rows are tested in core
([bench/sift_index/tests.rs](../../crates/sfmtool-core/src/bench/sift_index/tests.rs)):
an index matched to the same images in its order, in another order, and to
images one of which it lacks while it holds one they lack. The staleness test
refuses every such index but the first, so the viewer's tests hand over an index
with its rows reversed without that test: in the place of the one a node holds for
the descriptor search and an Expand All Track Views run, and directly to the
cluster-patches build. Each reads it as the node's images of the same names.

The Scene tree row's three texts and its menu are in
[scene_graph/tests.rs](../../crates/sfm-explorer/src/scene_graph/tests.rs),
through whole headless frames: the rows saying `none`, counting a current
index's descriptors and reading `stale`; its menu carrying the build, the open
and the close, and opening from a right-click on the row's **name** rather than
only on the status text beside it; the three hovers, aimed at the name for the
same reason -- the file and its counts, the build's destination on a node with
no index, and the save-first sentence on one with nowhere to put one; the
reconstruction row's menu carrying the build above *Convert to Embedded
Patches*; and an unsaved node's build entry greyed.

The search entry's three labels are in
[track_view/body/tests.rs](../../crates/sfm-explorer/src/track_view/body/tests.rs), with
the assertion that choosing a build label asks for the build and asks for no
search, and that the panel draws no index row of its own.

The wire is in [mcp/tests/render.rs](../../crates/sfm-explorer/src/mcp/tests/render.rs):
the `index_files.sift_index` object under `get_bench`, the three index-files
tools parsing and reaching the viewer, and the search refused with the state's
own sentence.

## Non-goals

The viewer does not verify that an index's descriptors are the bytes the `.sift`
files hold; it compares the recorded content hash and stops there, which is what
makes the check cheap enough to run at every open. A full verification is the
`.kdf` format's own
([`../formats/kdf-file-format.md`](../formats/kdf-file-format.md)).

The viewer does not watch the filesystem. A `.sift` file rewritten under a
running viewer leaves the index reading current until the person rebuilds it or
opens it again.
