# The SIFT Index

A reconstruction's **SIFT index** is one file holding every SIFT descriptor its
photographs contain, arranged so that "which other photographs contain this
patch" can be answered in milliseconds rather than by comparing the patch
against every descriptor of the capture in turn. A run of an op that reads it builds
it where the workspace has none, as the viewer's *Build Index Files* does on request.
The viewer finds it in the workspace whenever something needs it, and queries it when
a person asks a track on the bench to find the images it is missing. It is a
`.kdf` file -- a randomized k-d tree forest
([`../core/features/randomized-kdtree-forest.md`](../core/features/randomized-kdtree-forest.md))
-- in a directory of the workspace, named by a key of the images it holds
features of, so every reconstruction with those images finds the same one. It is
one of the two **index files** a bench search reads, built together with the
other, the cluster patches made from it, by one operation
([index-files.md](index-files.md)); this spec is the index's half of that pair.

An index is an index of one set of images and one extraction of their features.
The key names exactly that, so the question "is there an index of this
reconstruction" is whether one file is there, and a file that is there answers
for the reconstruction as it stands. Nobody opens or closes one: the viewer, a run
of an op from Python and `sfm xform` each ask the
[workspace cache](../core/workspace/workspace-cache.md#the-sift-index), which looks for
the file the key names, so they agree about the same reconstruction. A match the index returns names an image by
its position in the index's own image table, and the candidate that match becomes
names an image by its position in the reconstruction's; a query takes the one to
the other by the image's name (§ "Rows and images").

## Where the file lives

`<workspace>/.sfm-sift-indexes/<key>.kdf`, with the key as 32 hexadecimal
digits. The workspace is the one the reconstruction resolved when it was loaded
([`../workspace/workspace.md`](../workspace/workspace.md)).

- **At the workspace's root**, and not under the feature folder:
  `feature_prefix_dir` is a folder beside each image directory, so a workspace
  with images in several directories has several, and one index covers them all.
- **A cache directory**, as `.sfm-mipmaps/` is
  ([`../core/camera/mipmaps.md`](../core/camera/mipmaps.md#the-mipmap-directory)).
  A build writes a `CACHEDIR.TAG` in it. The directory, or any file in it, can be
  deleted at any time, at the cost of building the index again. sfmtool writes no
  `.gitignore`, so a user who keeps a workspace in git adds the directory to their
  own.
- **Nothing removes an index.** Each set of images and each extraction that a
  person or a run builds for leaves a file, until someone deletes it.
- **`sfm ws upgrade` leaves the directory alone**
  ([ws-upgrade-command.md](../cli/workspace/ws-upgrade-command.md)). The key holds
  the format version, so an index rewritten in place at another version would keep
  a name that nothing looks for.

A reconstruction saved under another name, and a second one with the same images,
use the index that is there, whatever their poses, their points and the order of
their images. One that was never saved uses it too, as long as it has a workspace, and
a run on it builds the index. *Build Index Files* needs a `.sfmr` file, for the cluster
patches that are written beside it, and until there is one every such entry is greyed
with *"Save ‹label› first: the cluster patches are written beside the .sfmr file."*

sfmtool 0.3 to 0.4.1 wrote the index of `<stem>.sfmr` beside it, as
`<stem>-sift-index.kdf`. Such a file is not looked for, moved or deleted.

## The key

`SiftIndexKey` is the XXH3-128 of a compact JSON record of three fields, in this
order and with no space between tokens:

```json
{"feature_prefix_dir":"features/sift-sfmtool-<hash>",
 "images":[["frames/a.jpg","<content_xxh128>"],["frames/b.jpg","<content_xxh128>"]],
 "kdf_version":4}
```

| Field | Contents |
|-------|----------|
| `feature_prefix_dir` | The folder the reconstruction records its `.sift` files are in, relative to each image's directory. Its name ends in a hash of the feature tool, type and options ([workspace.md](../workspace/workspace.md#feature-prefix-directory)), so it stands for those too. It is the reconstruction's copy and not the workspace file's, because the `.sift` files are found by it. |
| `images` | For each image that has a `.sift` file: its name, which is its path relative to the workspace, and the `content_xxh128` that file records ([sift-file-format.md](../formats/sift-file-format.md#content_hashjsonzst)), as 32 hexadecimal digits. In the image name order ([sort-images.md](../core/reconstruction/sort-images.md)). |
| `kdf_version` | The `.kdf` format version the release writes. |

- **The content hash is read from each `.sift` file on disk**, and not from the
  reconstruction, for two reasons: an `embedded_patches` reconstruction carries
  image hashes and no `.sift` hashes, and a search reads its query keypoints from
  the `.sift` on disk, so the file on disk is the thing the index has to agree
  with. Reading it decodes no feature.
- **An image without a `.sift` file is not in the key**, since it adds nothing to
  the index.
- **An index over more images than the reconstruction's has another key.** A
  forest query returns its nearest descriptors across the whole corpus. Hits from
  images the reconstruction does not have would be dropped after the fact, and
  they would already have taken the places of hits from images it does have, so
  the answer differs from the one an index over its own images gives.
- **The key does not depend on where the workspace is**, so a workspace can be
  moved with its indexes. It does not cover the settings the forest is built
  with, which are constants of the build and which the file records in its
  `provenance`.

**A file says its own key.** The same record can be made from a `.kdf` alone, from
the `feature_prefix_dir`, the image table and the format version it records,
leaving out the rows with a zero content hash (`SiftIndexKey::of_index`). An index
found by its name is opened and its own key compared with the name. On a
difference it is not used: the reconstruction has no index, a warning says why,
and a build replaces the file.

## none and current

An index is `none` or `current`, and never stale.

| State | Meaning | A bench search |
|-------|---------|----------------|
| `none` | The workspace has no index with the key of this node's images. | Refused; the entry offers the build |
| `current` | It has one. | Runs |

Extracting an image's features again with another result, adding or removing an
image that has a `.sift` file, and moving the node to another
`feature_prefix_dir` each give the node another key, whose index is there or is
not. The file of the key before stays, so undoing the change finds it again with
no build.

An index that is there and does not open is not a third state: the node reads
`none`, and the Action Log carries one failed row saying which file it was and what
the format reader said about it. A `.sift` file that cannot be read has the same
effect, since the key cannot be computed without it. The row's hover text and the
search's refusal then give that error, and do not say that there is no index; a run
of an op that reads the index fails with it, as it does from Python.

### When it is looked for again

What a look came to is **held** per node: the open forest and its rows, or that
there was none. This is what the panels show between two looks and not a state that a
person sets. The forest is the workspace cache's
([workspace-cache.md](../core/workspace/workspace-cache.md#the-sift-index)), of which
the viewer has one for each workspace, so two nodes with the same images, and a run on
either, hold one open file. A look (`WorkspaceCache::look_for_sift_index`) reads again
only what has changed:

| What it sees | What it reads |
|--------------|---------------|
| Every `.sift` file and the index file as they were | nothing; the forest stays |
| The `.sift` files in a state that the cache has the key of, and the index file appeared, gone or written again | the index file, by that key |
| A `.sift` file appeared, gone, or with another modification time or length; or another set of images; or another `feature_prefix_dir` | the metadata of every `.sift` file, for the key, and then the index file, unless it is open already |

A look that failed is repeated in full by the next step, menu, tooltip or reply that
asks. The states on disk are read before what they are the states of, so a file that
changes during a look is seen by the next one. A file whose length and modification time
are both as they were is taken as unchanged, so a `.sift` file written again with the
same length within one tick of the file system's clock is not seen to have changed.

There are three moments to ask, by what each can afford:

- **Each frame that shows something of the index** (`refresh_index_files`: the Scene
  tree, Track View, an image menu) costs one stat for each node it asks about, of the file the
  key names, or of the workspace's `.sfm-sift-indexes` directory where there is no
  key. That sees the index file built, deleted or replaced, by this viewer or by
  another program. A frame after a version landed also compares the node's image
  names and `feature_prefix_dir` with those of the look, which sees an image added,
  removed or renamed and the switch *Build SIFT Files* makes, with their undo and
  redo. A version that moves geometry, poses or the bench costs nothing more, and one
  that only puts the images in another order keeps the index and matches its rows to
  the images again. It does **not** ask about the `.sift` files, since that is a stat
  for each image.
- **Each step that reads the index, and each reply on the wire that reports it**
  (`look_for_index_files`) stats every `.sift` file too: a descriptor search, *Create
  Track Here*, *Find Nearby Tracks*, *Resect Image* (for the cluster patches, which are
  judged against the index), the build of the index
  files, and `get_bench`, `get_scene` and the other replies with an `index_files`
  object. *Build SIFT Files* asks when it ends, and so does a run of an op that asked for
  the index, however it ended, so the row has an index that the run built. So a step goes by the `.sift` files as
  they are when it starts, also where the row still shows what the frame before had.
- **Each menu or tooltip that goes by the index files, once, as it opens**, asks as a
  step does: Track View's row menu, which offers the search or the builds; the image menu
  of a Scene tree image row, of an Image Browser thumbnail, of a frustum and of a Colour
  Model panel row, for *Resect Image*; the menus of the reconstruction row and of the
  three Index Files rows, for the name of the build entry; and the tooltips of those
  three rows. The frames that go on showing it do not ask again. So `.sift` files that
  another program wrote or put back, such as `sfm sift --extract`, leave no entry out
  and none greyed, and opening any of these corrects the row. A row's text alone, with
  no menu or tooltip opened, is as the last look had it.

**A run of an op asks on its worker, as it runs**, and not when it is started
([../ops.md](../ops.md#the-surfaces)). It can wait in its queue behind the build of the
very index, for another node of the workspace with the same images, and it then finds
what that build wrote. Where there is no index it builds it, and first the `.sift` files
of the images that have none, in the phases `build SIFT features` and `build SIFT index`
([workspace-cache.md](../core/workspace/workspace-cache.md#the-sift-index)).

**The viewer's looks read files on eight threads of their own**, which do nothing else
(`on_look_threads`), and not on the global rayon pool. The GUI thread is not one of that
pool's threads, so a loop of the pool would wait there until a run of an op or a build
leaves one free, and hold the frame, or an MCP call, for as long.

**What a look costs.** Over 17,000 `.sift` files that the system has cached, the
stats of all of them take about 0.3 s (0.4 s in a plain loop), and reading their
metadata for the key about 0.35 s more (1.4 s in a plain loop); over the
hundreds of images of a usual capture both are a few milliseconds. Opening the `.kdf`
decodes no tree and no descriptor block
([`../core/features/lazy-kdforest-query.md`](../core/features/lazy-kdforest-query.md)).
A workspace with no index directory costs one stat per image and one for the
directory. Apart from the run of an op, looks are made on the GUI thread, so the first
look at a capture of that size holds one frame for about 0.7 s, and a later one for the
0.3 s of the stats, or for 0.7 s again when a `.sift` file has changed.

Whenever the index a node holds changes, the cluster patches are judged again against
it, because they are only current beside the index they were made from
([index-files.md](index-files.md) § "When the cluster patches are stale").

**A look builds nothing.** An index that is not there is the ordinary state of a
reconstruction, and the row says `none` rather than refusing anything: opening a file or
showing its row writes nothing in its workspace. Only a run of an op that reads the index
and the two build entries do. A look that finds an index the node did not hold writes one
Action Log row, *"Found the SIFT index of ‹label›: ‹file› with N descriptors"*, also
where a run has just built it, but not after *Build Index Files*, whose own row names the
file. The row is attributed to the
**viewer** rather than to whoever was acting: nobody asked for it, and it lands in the
middle of the step that set it off, so attributing it to that step's actor would make it
the last row the step wrote -- and a wire reply that reports the step's own
sentence would report this one instead
([`action-log.md`](action-log.md)).

## Rows and images

What an index finds in an image is named by the **row** that image has in the
index's image table, and a track or a cluster names it by its index in the
reconstruction. `SiftIndexRows`, in core's
[bench/sift_index.rs](../../crates/sfmtool-core/src/bench/sift_index.rs), says
which row is which image, both ways. It is made by image name, once, where the
index is found for the reconstruction, and whatever reads the index goes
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

- **A build writes the rows in the image name order**, one for each image that has
  a `.sift` file. A reader takes them in any order.
- **A row need not have an image.** What the index finds in a row whose image
  the reconstruction does not hold is left out.
- **An image need not have a row.** One with none, as one without a `.sift` file,
  is searched from as an image with no features is.
- **An index with a row for none of the images**, as one that records no image
  table has, is refused by the queries that count their inputs
  (`InputMismatch`, `SiftIndexImages`), as is one whose rows were matched to
  another number of images than the query is given.

The order of the rows affects a search's answer in two ways: images that match
with equally many inliers are listed in the order of their rows, and each image's
fit draws its samples from a seed that includes its row, so an index with the same
features in another order can give a slightly different warp.

The readers are `search_descriptors`, and through it the searches of Create
Track Here, Find Nearby Tracks and Expand All Track Views, and the build of the
cluster patches ([index-files.md](index-files.md) § "The phases"). The viewer
holds the rows beside the forest and makes them again when the node's images are in
another order; the build of the cluster patches makes its own, from the image names
it was started with, because it may run over an index the viewer does not hold yet.
The Python binding `sfmtool.bench.search_descriptors` is given a forest and no
reconstruction, so its `image_names` argument, the reconstruction's names in its
order, is what the rows are matched to.

## The Scene tree row

Each reconstruction node carries an **Index Files** group last among its group
rows, after Points and after Patches where that row is present, and the **SIFT
Index** row is its first child, above the Cluster Patches row
([`scene-graph.md`](scene-graph.md) § "Tree rows",
[index-files.md](index-files.md) § "The Scene tree rows"). They are the one
part of a node that is files on disk rather than something the node holds.

```
      SIFT Index   1.2M descriptors          current
      SIFT Index   none                      dimmed
```

- Hover text: the file, then its descriptor and image counts. With
  no index it is *"No SIFT index file is there."* and, under it, *"A build
  writes one in ‹workspace›/.sfm-sift-indexes"*. It names the directory and not
  the file, whose name depends on what the `.sift` files hold when the build reads
  them. A node that a build is refused on for want of a `.sfmr` file gets the same
  *"Save ‹label› first"* sentence its menu entries are greyed with.
- The row selects nothing and has no children, and carries no eye: nothing here
  is drawn in the viewport. It follows the tree's other conventions -- fixed
  height, an explicit id, one click target across the row. **The row's texts are
  drawn non-interactive on top of that target**, as the reconstruction row's
  are: egui gives a bare label `Sense::click_and_drag()` so its text can be
  selected, and a label drawn after the row wins every pointer hit that lands on
  it, which leaves the name the one part of the row with no menu and no hover
  ([`scene-graph.md`](scene-graph.md) § "Tree rows").
- Its context menu carries *Build SIFT Files* and *Build Index Files* (reading
  *Rebuild Index Files* when the node has either index file), each greyed with its
  own sentence while the node is busy. It has no *Open...* and no close, since the
  index is found and not opened.
- While the build runs the row reads `building...`; progress and cancellation
  are the background task's own
  ([`background-tasks.md`](background-tasks.md)).

The reconstruction row's context menu carries *Build Index Files* (*Rebuild
Index Files* when the node has either file) too, above *Convert to Embedded
Patches*, under the same gate. It is where a person looks first.

## The search entry

In Track View a row's context menu offers *Find matches by SIFT
query* when the workspace has an index of the node's images
([`track-view.md`](track-view.md) § "Row gestures"). When it has none, the entry
itself is the remedy:

- The entry reads *Build Index Files*, or *Rebuild Index Files* when the cluster
  patches are open without an index, and starts the build.
- When the build cannot start -- a busy node, no `.sift` files, no path on disk
  -- the entry is greyed with that refusal. The one for no `.sift` files ends
  naming *Build SIFT Files*, the entry above it, or why those cannot be built
  ([index-files.md](index-files.md) § "Naming the first missing step").

The label is the one every menu uses, `AppState::index_files_build_label`, so
the three places a build is offered never disagree on what it is called.

The build does **not** run the search when it finishes. A build over a large
capture takes long enough that the person has moved on, and a search that lands
candidates on a track unasked is a surprise.

## Building one

The index is the first half of the index-files build
([index-files.md](index-files.md) § "Building them"), a background task over
every `.sift` file the node's images resolve to, reporting the phases `read
descriptors`, `build forest` and `write index`, with `count features` and `read
features` under the first of them. It is core's `build_sift_index`, called through the
workspace cache as a run of an op calls it, so the two do not build at once. It writes
the index at the path its key names, replacing what is there, and reads back what it
wrote, which the cache keeps open. The node looks for its index when the build lands, so
it holds what was built unless its images or their `.sift` files have changed since. A
build keeps the index that is there, instead of building it again,
when the cluster patches are the file that is missing or out of date; the rest of
this section is what happens when it does build one. *Rebuild Index Files* on a
node whose two files are current writes both again, the index at the same path.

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
whatever order the workers finish and every row still lands where the image name
order puts it. **Sizing the buffer once is also what keeps the peak down**: 40.6M
descriptors are 5.2 GB, and a buffer grown by appending holds the old and the
new copy at every doubling. Only the descriptors, the keypoint centres, the
affine shapes and the content hashes are expanded -- the thumbnail every `.sift`
also carries is left compressed, which takes a sixth off the read before any of
it is parallel
([`../formats/sift-file-format.md`](../formats/sift-file-format.md)).

The cancel flag is read in front of each file in both passes, so a stopping
build finishes at most one file per worker and hands back nothing. A file that
cannot be read fails the build naming it, and when several cannot, the one named
is the first in the image name order rather than the first a worker reached, so the
same capture fails the same way twice. The corpus buffer is let go of as soon as
the forest holds its own copy, which is before the write, the longest of the
three stages.

**The key is of what was indexed.** The build computes it from the content hash
each archive recorded when its descriptors were read, so the name says what the
file holds even where a `.sift` file was replaced while the build ran.

**A build writes straight at the key's path and replaces what is there.** The
writer is asked for that replacement by name
([`../core/features/lazy-kdforest-query.md`](../core/features/lazy-kdforest-query.md)):
a rebuild is the person asking for *this* index to be written again. The archive
still goes into the writer's own temporary sibling in the target's directory and
is renamed over the target once it is whole, which makes the last step a rename
rather than a copy across filesystems, and until that instant the index that is
there stays exactly as it was. So a rebuild that is cancelled ten seconds in, or
that fails on its last block, leaves the working index standing rather than
replacing it with nothing, and leaves nothing of its own beside it. The viewer
keeps no temporary name of its own: a second layer of it would put two files where
the writer already guarantees one.

The corpus it writes carries **one image-table row per image that has a `.sift`
file**, in the image name order. Each row records the image's feature tool hash and
`.sift` content hash, read off the very archive the descriptors came out of. The
workspace it records is found from the file by the `relative_path` `..`.

**A workspace that cannot be written is an error that names the path**, and the
node is left with the index it had. Core's build also answers for a
reconstruction with no `.sift` file, or with none that holds a feature, by an
error and no file.

**The path is spelled in one convention.** A path the session was handed can be
spelled with either separator, and a name joined onto it comes out as
`…\runs/.sfm-sift-indexes`: it opens, and it reads in the row, the reply and
the log as two conventions arguing. The index path is rebuilt from its
components where it is formed, so what the tree, the wire and the Action Log say is
the platform's own spelling throughout.

**Building is not a version.** An index is a file in the workspace; the
reconstruction and the bench are untouched, so there is nothing for Undo to take back,
and what the build writes is one Action Log row of kind `Bench`, which names both files
it wrote.

## The interface

The index lives in [sift_index.rs](../../crates/sfm-explorer/src/sift_index.rs),
what the last look came to per loaded node on `AppState`; what it shares with the
cluster patches -- the state word, the build and the look for the pair -- is in
[index_files.rs](../../crates/sfm-explorer/src/index_files.rs). The key, the
directory, the look on disk and the build are in core's
[bench/sift_index.rs](../../crates/sfmtool-core/src/bench/sift_index.rs). The
[workspace cache](../core/workspace/workspace-cache.md#the-sift-index), which every
surface asks, keeps what they find open and builds what is missing. The Scene tree's rows and their menus are in
[scene_graph/](../../crates/sfm-explorer/src/scene_graph/), the search entry in
[track_view/body/table.rs](../../crates/sfm-explorer/src/track_view/body/table.rs),
and the wire in [mcp/bench.rs](../../crates/sfm-explorer/src/mcp/bench.rs).

In core:

```rust
/// The directory at a workspace's root that its SIFT indexes are in.
pub const SIFT_INDEX_DIR_NAME: &str = ".sfm-sift-indexes";

pub struct SiftIndexKey(/* u128 */);
impl SiftIndexKey {
    /// Of the images of `recon` that have a `.sift` file; `None` when none has.
    pub fn of(recon: &SfmrReconstruction, progress: &Progress<'_>)
        -> Result<Option<Self>, KdfError>;
    /// The key to look for an index by, or why there is none to look for. Where
    /// there is none it reads no `.sift` file.
    pub fn to_look_for(recon: &SfmrReconstruction, progress: &Progress<'_>)
        -> Result<Result<Self, SiftIndexAbsent>, KdfError>;
    /// The index of this key in a workspace, for a caller that still has the
    /// key. `find_sift_index` is this after `to_look_for`.
    pub fn open_index(&self, workspace_dir: &Path, options: KdfOpenOptions, progress: &Progress<'_>)
        -> Result<Option<FoundSiftIndex>, KdfError>;
    /// The key an open index has by its own contents.
    pub fn of_index(forest: &LazyKdForestU8) -> Option<Self>;
    pub fn index_path(&self, workspace_dir: &Path) -> PathBuf;
}

pub struct FoundSiftIndex { pub path: PathBuf, pub key: SiftIndexKey, pub forest: Arc<LazyKdForestU8> }

/// The workspace's index of the images of `recon`, or why there is none:
/// `NoFeatures` where no image has a `.sift` file, else `NotBuilt`. Keeps nothing
/// and builds nothing.
pub fn find_sift_index(recon: &SfmrReconstruction, progress: &Progress<'_>)
    -> Result<Result<FoundSiftIndex, SiftIndexAbsent>, KdfError>;

/// Build it, write it at its key's path and open it.
pub fn build_sift_index(recon: &SfmrReconstruction, progress: &Progress<'_>)
    -> Result<BuiltSiftIndex, BuildSiftIndexError>;
```

```rust
let built = build_sift_index(&recon, &progress)?;
let found = find_sift_index(&recon, &progress)?.expect("it was just built");
assert_eq!(found.path, built.path);
```

**An absent index is an answer and not an error**, because a caller such as Expand
All Track Views goes on without one; a file that is there and cannot be read is an
error that names it.

In the viewer:

```rust
/// One node's SIFT index, as a look found it.
pub(crate) struct SiftIndex {
    pub(crate) path: PathBuf,
    pub(crate) forest: Arc<LazyKdForestU8>,
    pub(crate) rows: Arc<SiftIndexRows>,
    pub(crate) images: usize,
}

/// What the last look came to; `AppState` holds one per node.
pub(crate) struct SiftIndexSlot { /* … */ }

impl SiftIndex {
    pub(crate) fn feature_count(&self) -> usize;
    /// The forest and its rows, as a job takes them to its worker.
    pub(crate) fn handle(&self) -> SiftIndexHandle;
}

/// In index_files.rs, shared with the cluster patches.
pub(crate) enum IndexFileState { None, Current, Stale }

/// Where a build writes `node`'s index: its workspace's `.sfm-sift-indexes`.
pub(crate) fn index_directory(node: &SceneNode) -> PathBuf;

impl AppState {
    pub(crate) fn sift_index(&self, id: ReconId) -> Option<&SiftIndex>;
    /// `None` or `Current`.
    pub(crate) fn sift_index_state(&self, id: ReconId) -> IndexFileState;

    /// Look for the node's index where a frame can afford to ask. Called
    /// through `refresh_index_files`.
    pub(crate) fn refresh_sift_index(&mut self, id: ReconId);
    /// Look for it as the files are now. Called through `look_for_index_files`
    /// and by the search.
    pub(crate) fn look_for_sift_index(&mut self, id: ReconId);
    /// The one cache of a workspace, which looks and runs go through.
    pub(crate) fn workspace_cache(&self, workspace_dir: &Path) -> WorkspaceCache;
    /// Why the last look could not tell, such as an unreadable `.sift` file.
    pub(crate) fn sift_index_look_error(&self, id: ReconId) -> Option<String>;

    /// Why a search cannot query this node's index, or `None` when it can.
    pub(crate) fn sift_index_search_refusal(&self, id: ReconId) -> Option<String>;
    /// Why there is no `.sift` file to index, which the build's gate asks,
    /// ending on what makes the `.sift` files.
    pub(crate) fn sift_sources_refusal(&self, id: ReconId) -> Option<String>;
    /// Whether any image has a `.sift` file where the node looks for it.
    pub(crate) fn has_sift_sources(&self, id: ReconId) -> bool;
}
```

The build and its refusal are the pair's and are in
[index-files.md](index-files.md) § "The interface".

`refresh_index_files` is what a panel calls each frame, and `look_for_index_files` what
a step calls as it starts and the dock or the Scene tree as a menu or a tooltip opens
(§ "When it is looked for again"). Each asks about both files, the index first.

`sift_index_search_refusal` is the single gate a search passes: the greyed
entry, the step and the wire refusal are one sentence, so a caller that asks
anyway is told what the menu already said. With no index it reads *"The workspace has
no SIFT index of the images of ‹label›."* and ends on the index files' remedy
([index-files.md](index-files.md) § "Naming the first missing step").

## The wire

`get_bench` reports the index under `index_files.sift_index`, and each node of
the `get_scene` reply carries the same `index_files` object
([`mcp-server.md`](mcp-server.md), [index-files.md](index-files.md) § "The
wire"):

```json
{
  "state": "current",
  "path": "/runs/.sfm-sift-indexes/5d1f0c27a3e94b6d8f20c41b7e6a9d53.kdf",
  "descriptors": 1204551,
  "images": 243
}
```

`path` is the file. It, `descriptors` and `images` are `null` when there is
none. `images` counts the images the index has a row for, which are
those with a `.sift` file.

`build_index_files` makes the index and the cluster patches on a worker thread, and
pushes no version. No tool opens or closes an index, and none takes the path of one.
`search_bench_track_descriptors` needs `state: "current"` and is refused otherwise.

## Testing

The key, the look and the build are core's
([bench/sift_index/tests.rs](../../crates/sfmtool-core/src/bench/sift_index/tests.rs)).
The key: equal to the hash of the record written out in the test, the same for the
images in another order, for a moved workspace and with an image that has no `.sift`
file, and another for an image added or removed, features extracted
again, another `feature_prefix_dir` and another format version. The build: the file at
the key's path beside a `CACHEDIR.TAG`, its rows, hashes and recorded workspace, and
found again; the bytes of one thread's build; the first unreadable file named; its
fractions moving past the read's share and past the write's; a cancel during the read
and one during the write leaving no file of their own and the index that was there.
The look: nothing used under another key's name, or from beside the `.sfmr`, with an
error that names a damaged file; and `NoFeatures` against `NotBuilt`.

The rows are tested there too: an index matched to the same images in its order, in
another order, and to images one of which it lacks while it holds one they lack.
The viewer's tests hand over an index with its rows reversed: in the place of the one
a node holds for the descriptor search and an Expand All Track Views run, and directly
to the cluster-patches build. Each reads it as the node's images of the same names.

The viewer's are in
[sift_index/tests.rs](../../crates/sfm-explorer/src/sift_index/tests.rs), headless
over a temporary directory holding a `.sfmr` path, a `.sift` file per image but one, a
photograph per image for the cluster-patches half of the build, and real built index
files. Covered: the directory spelled with one kind of separator; the refusals to
build; the node holding what a build wrote, over both an `embedded_patches` and a
`sift_files` node; core's look finding it from the saved and loaded `.sfmr`, as a run
of an op from Python does; two nodes with the same images, one of them never saved,
sharing it; an image removed and the removal undone; `.sift` files rewritten, added and
removed under it, seen by a look; a version that moves no image reading no `.sift` file,
and one that reorders the images matching the rows again; the index file deleted, put
back, and built by another program, each seen by the next frame; a look at files that
hold what they held keeping the forest; a search refused by the `.sift` files as they are
when it starts; a look finishing while every thread of the global rayon pool is taken;
the look at an absent file being silent and
remembered, and one at a damaged file writing one row; the file an earlier release wrote
beside the `.sfmr` left alone; and a cancelled rebuild leaving the index byte for byte
as it was, with no temporary file beside it.

A run of Expand All Track Views finding the index that the build before it in the queue
wrote, sharing its open forest, and building it again once the file is deleted or a
`.sift` file has changed, with the node's row then showing it, is in
[expand_all_track_views.rs](../../crates/sfm-explorer/src/state/edits/run_op/tests/expand_all_track_views.rs).

In Python,
[test_expand_all_track_views_rust_bindings.py](../../tests/rust_bindings/ops/test_expand_all_track_views_rust_bindings.py)
writes an index at a path it computes from the record above, and a run of the op
finds it, and on a workspace with no features a run builds the index at that path.

The Scene tree row's texts and its menu are in
[scene_graph/tests.rs](../../crates/sfm-explorer/src/scene_graph/tests.rs),
through whole headless frames: the rows saying `none` and counting an index's
descriptors; its menu carrying the builds and no open or close, and opening from
a right-click on the row's **name** rather than only on the status text beside it;
the three hovers, aimed at the name for the same reason -- the file and its
counts, the build's destination on a node with no index, and the save-first
sentence on one never saved; the reconstruction row's menu carrying the build
above *Convert to Embedded Patches*; an unsaved node's build entry greyed; and each menu
and the tooltip looking as it opens. That Track View's row menu and the image menu of
the Image Browser and of a frustum look once, as they open, that the dock looks when
the Colour Model panel reports its image menu opening, and that Track View then asks
again whether there are `.sift` files to index, is in
[dock/tests.rs](../../crates/sfm-explorer/src/dock/tests.rs). That the Colour Model
panel reports the opening once is in
[colour_model_panel/tests.rs](../../crates/sfm-explorer/src/colour_model_panel/tests.rs).

The search entry's labels are in
[track_view/body/tests.rs](../../crates/sfm-explorer/src/track_view/body/tests.rs), with
the assertion that choosing a build label asks for the build and asks for no
search, and that the panel draws no index row of its own.

The wire is in [mcp/tests/render.rs](../../crates/sfm-explorer/src/mcp/tests/render.rs):
the `index_files.sift_index` object under `get_bench`, `get_scene` reporting the
`.sift` files as they are, the tools and the argument that opened and closed an index
refused as unknown, and the search refused with the state's own sentence.

## Non-goals

The viewer does not verify that an index's descriptors are the bytes the `.sift`
files hold; it compares the recorded content hashes, through the key, and stops
there, which is what makes the check cheap enough to run at every look. A full
verification is the `.kdf` format's own
([`../formats/kdf-file-format.md`](../formats/kdf-file-format.md)).

The viewer does not watch the `.sift` files. The row of a node whose `.sift` files
were rewritten under a running viewer shows the index it had until a step, a menu, a
tooltip or a reply looks (§ "When it is looked for again").

No step takes an index other than the one the workspace has of the node's images.
