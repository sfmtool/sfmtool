# Background tasks: work that outlives a frame

A long operation runs on a worker thread as a **background task**, rather than
inside the frame that asked for it, and a **Background Tasks** panel under the
Scene tree says what is running, on which node, how far along it is, and what it
has spent its time on so far. The window keeps drawing, the scene keeps
answering, and an agent's call is answered while the work goes on. A tool that
starts one gets its result directly if the work is quick and a handle to poll if
it is not, and `get_background_tasks` answers about the task from either side of
that line.

An **operation** is the kind of work, `Bundle adjust`; a **task** is one run of
one, on one node (or, for an open, on none), with an id of its own. Tasks run
from two **queues**, slow and fast; each queue runs one task at a time, and the
two run at the same time (§ "Two queues"), so a bundle adjustment of one
reconstruction does not stop a person opening another file or fitting a track
on another reconstruction's bench. A task started while its queue is busy
**waits** behind the tasks already waiting there, and starts when they have
landed. The table under § "Two queues" names every operation, and tests
hold a copy of it to the code; they are of a few kinds. `Open` reads files and
makes them nodes (§ "Opening a file"), and `Load demo data` writes the demo
scene and opens it as a node (§ "Loading demo data"). The whole-reconstruction
edits, `Bundle adjust`, `Add images` and `Calibrate colour model` among them,
read one reconstruction and push its next version
([edits/README.md](edits/README.md)). The bench's steps, `Fit track`, `Grown
plane normal` and `Find nearby tracks` among them, run from the bench
([bench.md](bench.md)). `Find points` computes the track table
columns a `find_points` call needs and the track table cache lacks
([mcp-server.md](mcp-server.md) § "`find_points`"), and `Compute colour
residuals` reads the colour residual of every view from the photographs into its
own cache ([colour-model-panel.md](colour-model-panel.md#computing-them)).
`Switch camera model` is a camera model proposal's Apply: the switch of one
camera followed by the retriangulation of the tracks its images observe, as one
version ([edits/switch-camera-model.md](edits/switch-camera-model.md)); it polls the
flag on either side of the switch and inside the retriangulation. Every
operation is **cancellable**. Five of them are **quiet tasks**: work the viewer
starts by itself to keep a panel current, which runs from the fast queue,
gives way to every task someone asks for, locks no node, writes no row for
running and is not reported on the wire (§ "Quiet tasks"). `Live evaluation`
keeps the bench's measurements current
([bench.md](bench.md) § "Live evaluation"). `Camera model proposal` is a
camera model proposal's job: it switches the camera and, for its preview,
retriangulates the tracks while the proposal is open, and Apply installs its
answer instead of starting `Switch camera model` when it holds one for the
proposal's current generation
([edits/switch-camera-model.md](edits/switch-camera-model.md) § "The
proposal's job"). `Track Table columns` is the Track Table panel's table job:
it computes the stored track table columns the track table cache lacks for the
node the panel shows, and once it holds them, as a second run, the computed
columns the panel shows, bounds or sorts by ([track-table.md](track-table.md) § "Computing the
columns"). `Track Table reference picks` picks the reference observation of
each visible point that stores none, for the Track Table's *Crop* column
([track-table.md](track-table.md) § "The reference photograph"). `Build
mipmaps` makes the mipmaps of the out-of-core photographs the panels are
waiting for, a chunk a run (§ "Quiet tasks"). The open polls the
flag between files, between each file's stages, before every thumbnail it builds
and every photograph it decodes, and before every patch it renders, and a
cancelled open appends no node. The bench steps
that read photographs poll the flag on either side of the decode and inside the
kernels -- between the fit's rounds and between the views the localizer or
geometry selector renders, which is where their widened searches spend their
time. The descriptor search polls in front of the forest query and between the
candidates it found, and at the track stage around the decode of the photographs
it places them in and inside each search; the geometry search polls around reference construction,
between scored views, and between appended candidates. The adjustment polls
between its rounds and its iterations, the
conversion between its three stages and the images of its `.sift` read, the
retriangulation between its own three (and the consensus fit's also before
each of its rounds). Of the builds of the files a run reads
([index-files.md](index-files.md)), that of the SIFT index polls it
between the images it reads, as each leaf of the forest is placed, and
between batches of the blocks it writes, and that of the cluster patches in
front of every query of the self-join, between the photographs it decodes and
in front of every cluster it refines.
The extraction of `.sift` files polls it before each image starts and again before its
extraction and its write. Find points polls it between blocks of points as it
computes the columns, and Compute colour residuals between the photographs it
decodes and before each view it reads.

This covers the worker and what makes it safe, the panel, what the rest of the
viewer may do meanwhile, what is written when a task ends, and the wire.
The phases it draws come from the one `Progress` parameter every long
`sfmtool-core` function takes ([operation-progress.md](operation-progress.md)).

## Why the work moves off the frame

One operation dominates. A bundle adjustment of `dino_dog_toy-embedded` (85
images, 21 009 points, 392 489 observations) is **95 seconds** of solving, and
that is a small real reconstruction; a resection is 838 ms, and minutes where its
cluster patches have to be built first. Run inside
the frame that asks for it, an operation of that length means a window that for
its whole duration does not redraw, does not orbit, does not answer a keystroke
and does not answer an agent's call. The person at the window cannot tell a
solve that is working from one that has hung.

An agent fares worse than "no answer". A call made during a solve that long
exceeds the 30 second apply timeout
([mcp-server.md](mcp-server.md)) by a factor of three, and the timeout is not a
result: it says the call failed, about a solve that is going fine.

What the Action Log's breakdown says about those 95 seconds, read back over MCP:
87 of them are the damping ladder, 4.4 are linearisation and 2.9 are the normal
equations. So the panel has something worth drawing, and the operation it draws
has somewhere useful to point.

## Why this is safe here

The document model is value semantics
([document-model.md](document-model.md)). A version is an immutable
reconstruction behind an `Arc` plus an overlay that only that version owns; the
base is never written through, `Arc::make_mut` appears nowhere, and there is no
interior mutability in the document. A bulk edit is already a **pure function
from the value at the cursor to the next value**.

That is exactly the precondition for moving one off the GUI thread. The worker
takes a clone of the `Arc` and reads it; the GUI thread keeps drawing the same
allocation and cannot disturb it; and **the document itself needs no lock,
because no part of it is shared mutably**. Nothing here wraps `AppState` in a
lock or hands a worker a reference into the scene, and the reason it does not
have to is that the value model was built to make this possible.

Two small things are shared mutably, deliberately and under a lock, and neither
is the document: the collector the worker reports into and the panel reads
(§ "Reporting progress"), and the cancel flag. Both are a few words of state
that exist to be written by one thread and read by another, which is a different
thing from sharing a reconstruction.

The same argument says what is **not** safe: the GPU upload that follows a new
base. Uploads run against the device and the queue on the GUI thread, and moving
them is a different problem with a different answer. So the freeze shortens to
the upload, and what remains of it is legible rather than invisible.

How much remains is now measured rather than assumed, and for the first adopter
it is almost nothing. The frame that installed the 95 second dino adjustment
spent **6 ms** on uploads: the point positions moved, so their buffer was
rewritten, while the patch atlas and the thumbnails were reused untouched. So
backgrounding that solve turns a ninety-five second freeze into a few
milliseconds of one, and the earlier claim here that what remains is mostly
upload was true of an undo or an open and not of this.

An undo across a bulk edit is the case where the upload dominates, because it
installs a different base and the atlas has to be repacked. That is still worth
shortening and is not shortened here. The Action Log says which of the two any
given row was ([operation-progress.md](operation-progress.md)), so the question
is answerable before anybody writes code for it.

## Two queues

Every part of this that has to know something about a task (the queues, the panel,
the node lock, a cancel, the row it ends with) reads it from the task's
`TaskDescription`, which says what the task is called, whether it can be cancelled,
the kind of its Action Log row, how it is given a queue and whether it locks its node:

```rust
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Queue { Slow, Fast }

/// How a task of an operation is given its queue.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum QueueRule {
    Slow,
    Fast,
    SlowToBuildClusterPatches,
    SlowToBuildSiftIndex,
    /// By either file.
    SlowToBuildIndexFiles,
}

pub(crate) struct TaskDescription {
    pub(crate) name: &'static str,
    pub(crate) cancellable: bool,
    pub(crate) kind: Kind,
    /// Which queue it runs from, chosen once, when the task is started.
    pub(crate) queue: QueueRule,
    /// Whether it locks its node from the moment it is queued until it
    /// lands. Every task that pushes a version locks.
    pub(crate) locks: bool,
}
impl TaskDescription {
    /// Why there is none, for an op whose output ports give no kind.
    pub(crate) fn of_op(op: &dyn DynOp) -> Result<Self, &'static str>;
}
impl From<Operation> for TaskDescription;
```

A description comes from one of two places
([`background/description.rs`](../../crates/sfm-explorer/src/background/description.rs)):

- **An op of `sfmtool-ops`** ([../ops.md](../ops.md)). `TaskDescription::of_op` takes
  the name, the queue and whether a run can be cancelled from the op's `OpMeta`
  (`task_name`, `cost`, `cancellable`), and the kind and the lock from the roles of
  its output ports. A next version of a reconstruction is an `Edit`, a track on the
  bench, new or a next version, is `Bench`, and a new reconstruction is `File`; an op
  with several outputs has the first of these that one of them gives. A run locks its
  node where it pushes a version of it, so for each of these but `File`. An op with no
  output has no description, since a run that only measures may be a `Query` or a
  `Display`. The ops are Refine all normals, Expand all track views, Prune covered
  observations, Resect image, Convert to patch surfaces, Drop patch surfaces,
  Drop colour model, Fill surface gaps, Build patch cover, Calibrate colour model and
  Calibrate images not calibrated, which `AppState::start_op` runs
  ([../ops.md](../ops.md#the-surfaces)), and the bench's Grown plane normal and
  Masked plane normal.
- **A constant of `background::Operation`**, for every other operation in the table. The
  constant states the five facts itself, and `From` makes the description of them. The
  start functions, and the check of whether a start is refused, take either, so a
  constant is named only where its task is started or that is asked.

Whether a task is quiet (§ "Quiet tasks") is in neither: it is quiet when it is started
with `AppState::start_quiet_task`. The table's last column says which are.

| Operation | Queue | Locks its node | Quiet |
|---|---|---|---|
| Bundle adjust | slow | yes | no |
| Convert to embedded patches | slow | yes | no |
| Convert to patch surfaces | slow | yes | no |
| Drop patch surfaces | slow | yes | no |
| Calibrate colour model | slow | yes | no |
| Calibrate images not calibrated | slow | yes | no |
| Drop colour model | slow | yes | no |
| Clear inconsistent colour | slow | yes | no |
| Retriangulate all points | slow | yes | no |
| Retriangulate all points with the consensus fit | slow | yes | no |
| Refit all points | slow | yes | no |
| Refine all normals | slow | yes | no |
| Fill surface gaps | slow | yes | no |
| Expand all track views | slow | yes | no |
| Switch camera model | slow | yes | no |
| Prune covered observations | slow | yes | no |
| Build patch cover | slow | yes | no |
| Add image to tracks | slow | yes | no |
| Add images | slow | yes | no |
| Resect image | slow where the run would build cluster patches, fast otherwise | yes | no |
| Open | fast | no (it makes a new node) | no |
| Load demo data | fast | no (it makes a new node) | no |
| Search descriptors | slow where the run would build the SIFT index, fast otherwise | yes | no |
| Create track at pixel, Find nearby tracks | slow where the run would build the SIFT index or cluster patches, fast otherwise | yes | no |
| Fit track, Set track stage, Grown plane normal, Masked plane normal, Geometry search | fast | yes | no |
| Find points | fast | no; it pushes no version (it fills the track table cache) | no |
| Compute colour residuals | slow | no; it pushes no version (it fills the colour residual cache) | no |
| Live evaluation | fast | no; it does not start on a locked node (§ "Quiet tasks") | yes |
| Camera model proposal | fast | no; it pushes no version (Apply installs its answer), and an open proposal refuses every task on its node | yes |
| Track Table columns | fast | no; it pushes no version (it fills the track table cache), and it runs on a locked node (§ "Quiet tasks") | yes |
| Track Table reference picks | fast | no; it pushes no version (the panel keeps its picks), and it runs on a locked node (§ "Quiet tasks") | yes |
| Build mipmaps | fast | no; it pushes no version (it writes mip level files and fills the photograph cache), and it runs on a locked node (§ "Quiet tasks") | yes |

The **slow queue** holds the operations whose cost grows with the whole
reconstruction and that use every core, and the runs that build index files first; the
**fast queue** holds opening files, the bench steps and the quiet
tasks. The queue is never estimated from the
reconstruction's size, so nothing has to be measured before the queue is
known. Tests hold each operation's queue and lock to the table above.

**A task has a queue of its own**, given to it when it is started and kept until it lands.
For every operation but four it is the operation's. A resection, a descriptor search, a
*Create track at pixel* and a *Find nearby tracks* are quick where the files they read are
there and can take minutes where they have to build them ([index-files.md](index-files.md)
§ "What reads them"), so a run that has something to build is in the slow queue, and any
other in the fast one. `WorkspaceCache::would_build_sift_index` and
`would_build_cluster_patches` tell which, by a stat of each `.sift` file and of the files
the step reads, for the version at the node's cursor, on the threads that look for the
index files. A run that can build nothing, because no image has features and none can be
extracted, is in the fast queue, where it fails before it decodes a photograph. The answer
goes by the files at the start, and a task is not moved when they change while it waits. A
run whose file is deleted meanwhile builds it in the fast queue, and one whose files
another node's run has written meanwhile finds them, and is quick in the slow queue.

**Each queue runs one task at a time.** The slow queue's operations saturate the
machine, so two at once would finish no sooner than one after the other; a fit
of one track is short beside them, and running it in its own queue costs the
slow task some competition for the cores while it runs and saves the person a
wait of minutes. The two queues are independent: a fast task never waits for a
slow one, except through the node lock. **A task started while its own queue
runs another waits** behind the tasks already waiting there, in the order they
were started, and is not refused; the other queue does not hold it up. A task
someone asked for waits ahead of every waiting quiet task (§ "Quiet tasks"). When a
queue's running task lands, its next waiting task starts in the same poll
(`AppState::poll_background_tasks`), after the landed task's row is written.

**A locking task locks its node from the moment it is queued**, in either
queue, until it lands. A node is busy while a locking task is running on it or
waiting to. Every edit, undo, redo, history jump, save and close of a busy node
is refused with *"{label} is busy: {operation} is still running."*, or, for a
task that is waiting, *"{label} is busy: {operation} is waiting to run."*
(§ "What the rest of the viewer does meanwhile"), and so is starting a second
locking task on it, from either queue. So a node has at most one locking task
at any time, and nothing moves its cursor between the moment the task is queued
and the moment it lands.

**A task's job is built when it is queued.** The job builders check the node's
lock themselves (`resolve_switch`, `retriangulate_refusal` and the others check
`busy_refusal`), so they run before the task is queued and its lock is taken,
and a builder that refuses refuses the start. The job captures the value at
the cursor then, and because the node is locked from that moment, that value
is still the one at the cursor when the task starts. A task's own lock never
refuses it: it is taken after the checks, and the task starts from its queue
without asking again.

**A task that locks nothing runs beside a locking one.** Open makes a new node,
so it locks none and an open waits only for its queue. Find points reads the
value at its node's cursor and keeps its answer in the track table cache, so
it locks nothing and is not refused by a busy node or by an open camera model
proposal: it runs beside a bundle adjustment of the same node, against the
version on screen. A run that lands after its node's document serial has
moved is dropped with a failed row ([mcp-server.md](mcp-server.md)
§ "`find_points`"). Compute colour residuals locks nothing for the same reason,
and is in the slow queue because it decodes every calibrated photograph and
renders every view on every core. A run of it that lands after the serial has
moved is kept, for the version it read
([colour-model-panel.md](colour-model-panel.md#computing-them)).

The camera model proposal's job locks nothing either, but it does not meet a
locking task on its node: an open proposal refuses every task start on its
node (`proposal_refusal`), and a proposal cannot be opened on a busy node
(`switch_model_refusal`).

**Each task runs on a thread of its own**, a named `std::thread` spawned when
it starts, and its kernels use rayon's global pool. The queue decides only when
a task starts. A fast task running beside a bundle adjustment therefore shares
the pool with it, which slows the adjustment while the fast task runs
(§ "Open questions").

**Quitting** abandons every running and waiting task.

## Quiet tasks

A **quiet task** is work the viewer starts by itself to keep a panel current,
rather than work a person or an agent asked for. There are five quiet
operations: `Live evaluation`, the bench's live evaluation of one track
([bench.md](bench.md) § "Live evaluation"); `Camera model proposal`, the
job that switches an open proposal's camera and, for its preview,
retriangulates its tracks ([edits/switch-camera-model.md](edits/switch-camera-model.md)
§ "The proposal's job"); `Track Table columns`, the Track Table panel's
table job, which computes the stored track table columns the track table cache
lacks for the node the panel shows, and then the computed ones the panel needs ([track-table.md](track-table.md)
§ "Computing the columns"); `Track Table reference picks`, which runs the
reference-view rule for each point on screen in the Track Table that stores no
reference observation, one point after another, so its *Crop* cell knows which
photograph to cut ([track-table.md](track-table.md) § "The reference
photograph"); and `Build mipmaps`, which makes the mipmaps of the out-of-core
photographs the panels are waiting for (§ "Build mipmaps" below). Nobody
asked for any of them, so nothing someone
asked for waits behind them, and nothing reports them as the viewer being busy:

- **It gives way to a task someone asks for.** When a task that is not quiet
  is queued in the queue a quiet task is running in, or a locking task is
  queued, in either queue, on the node of a quiet task whose work waits for its
  node (`QuietSource::waits_for_its_node`, under "It is checked again when it
  would start", below), the quiet task's cancel flag is set
  (`AppState::give_way_to`). The table job and the reference picks do not wait
  for their node: each keeps its answer keyed by the serial it read, so a
  locking task on its node in the other queue leaves it running. It is not
  taken off its
  queue: the task that displaced it starts once the quiet task's worker
  reports that it has stopped, because a queue still runs one task at a time.
  How soon that is depends on how often its kernels poll the flag: an
  evaluation polls on either side of its decode, between its rounds and
  between the views it renders; the proposal's job polls before its switch and
  after it, and its retriangulation between its three stages, but the switch
  itself takes no `Progress`, so a cancel that arrives during it is read when
  it returns (§ "Open questions" has what that costs); the table job polls
  between blocks of points; the reference picks poll between their picks,
  between the photographs a pick decodes and inside the rule's renders;
  *Build mipmaps* polls before each photograph of its chunk and between each
  build's stages, so it stops within one stage of one build. Its
  source then queues
  it again, behind that task, as it already does for a cancelled run, so this
  loses at most the work the cancelled run had done.
- **Waiting tasks someone asked for start ahead of waiting quiet ones.** A task
  someone asked for is queued ahead of the first waiting quiet task; a quiet
  task is queued behind every task someone asked for and behind the waiting
  quiet tasks ahead of it in the fixed order among quiet tasks, its
  `QuietRank`: the camera model proposal's job, whose comparison and preview
  are on screen while a person decides whether to apply it, then *Build
  mipmaps*, since a panel is waiting on it, then the viewed
  track's evaluation, the focused item's, the Track Table's columns, the
  Track Table's reference picks, and then
  any other bench item's evaluation.
- **Each source keeps at most one waiting entry.** A source is one producer of
  quiet work (`QuietSource::CameraModelProposal`,
  `QuietSource::LiveEvaluation`, `QuietSource::TrackTableColumns`,
  `QuietSource::TrackTableReferencePicks`, `QuietSource::BuildMipmaps`). A
  new request replaces the
  source's waiting entry rather than adding a second, because a quiet task's
  input is the state of a panel and only the latest state matters.
- **It is checked again when it would start.** A waiting quiet task whose node
  has become locked since it was queued is dropped rather than started, and
  so is one queued into an idle queue on a locked node. The quiet task does
  not lock its node itself. A source says whether its work waits for its node
  (`QuietSource::waits_for_its_node`): the live evaluation's answer lands into
  the bench a locking task has captured and the proposal's job meets no locking
  task, so both wait. The Track Table's table job and its reference picks do
  not: they push no version and their answers are keyed by the document serial
  they read, so they start on a node a slow task holds and work on the version
  on screen, which is the value the slow task was handed; when that task lands
  its version the serial moves and they run again. *Build mipmaps* reads
  photographs and not a node's version, and is queued on no node, so it runs
  whatever a slow task holds.
- **A dropped or replaced entry is not a failure.** A quiet task's job is a
  `QuietJob`: the work, `FnOnce(&Progress) + Send`, which sends its answers to
  its source on the source's own channel, and a second closure the queue calls
  instead when it drops the entry unrun, which sends the source's *dropped*
  message. The source reads that as "not run", not as the end of its channel:
  the live evaluation records no failure and picks the subject again when its
  node is free, the proposal keeps neither a comparison nor an answer and
  queues the job again when it next wants it, the table job is queued
  again on the next frame the panel still lacks a column, and the reference
  picks on the next frame the panel still has a point on screen to pick for.
- **It writes no Action Log row for running and leaves no record.** It is not
  put in the ring of finished tasks, so a burst of evaluations during a slider
  drag, or of proposal jobs while Fit to θ is dragged, cannot push out the record of a task someone is waiting on, and it is
  never an idle line's last finished task. The live evaluation keeps its own
  *Evaluated {label}: the bars turned …* row, written when a verdict moves,
  because that row reports a change to the bench and not that the task ran.
- **It reports its answer through its source's own channel.** That covers a
  task with more than one answer: the proposal's job sends its switch's
  comparison as soon as the switch returns, and its answer after the
  retriangulation. The queue carries only that the task has finished (`Finished::Quiet`), so `Finished`
  gains no variant per quiet task, and nothing is installed, logged or kept
  when it lands. Its collector has no reporting hook: nothing draws its
  phases, so a phase it opens wakes no frame.
- **It is not reported as running.** `running_tasks`, `waiting_tasks`, `task`,
  the busy notice, `get_scene`'s `background_tasks`, `get_background_tasks` and
  `cancel_background_tasks` leave quiet tasks out, so a non-empty list still
  means "someone's work is running". Quiet tasks take their ids from a count
  of their own (`AppState::next_quiet_id`), so the ids the wire hands out stay
  consecutive. The panel shows a running quiet task in one dim line (§ "Quiet
  line").

No wire call waits on a quiet task. A `find_points` call whose columns are not
cached queues *Find points*, which is asked for, rather than a quiet task
([mcp-server.md](mcp-server.md) § "`find_points`"); a running table job is
asked to stop for it, and the two fill the same track table cache.

### Build mipmaps

A panel never makes a mipmap. One that needs an out-of-core photograph whose
mipmap is missing or stale, which the photograph cache answers as `Building`
([core/camera/photograph-cache.md](../core/camera/photograph-cache.md)
§ "In the viewer"), adds it to the front of a list shared with this task,
once while it is there, and draws its waiting state; the code is in
[build_mipmaps.rs](../../crates/sfm-explorer/src/state/build_mipmaps.rs).

- **Filled at open.** When a reconstruction opens, its open job reads the
  layout of each of its photographs that is in a workspace, one whose
  workspace file can be read, into the photograph cache (`request_layout`: a
  header
  read, the region test and the coarsest mip level file's record each, on
  the rayon pool, in the phase `mipmaps` of § "Opening a file"), and the GUI
  thread puts the out-of-core ones whose mipmaps are missing or stale on the
  list as it appends the node (`AppState::queue_opened_mipmaps`), in image
  order, behind every photograph a panel queued and ahead of those an
  earlier open queued. No image of a node that has just opened is selected,
  and the Image Browser strip shows it from its first image, so image order
  puts the strip's images first; a panel that shows one of the open's
  photographs, as Image Detail does an image selected later, moves it to the
  front, and the next run takes it, the running one left to finish. A
  reconstruction in no workspace reads no photograph for it and queues
  nothing.
- **Emptied on close.** Closing a node, or Close All, takes every photograph
  that no node left in the scene has off the list
  (`AppState::forget_closed_mipmaps`): no later run takes one that waits,
  and a run that has taken one in its chunk goes on to make it but does
  not put it back if it is cancelled, unless an open or a panel queues it
  again before the run ends, which adds no second copy. The list never
  holds a photograph twice. The same photographs opened in two nodes stay
  until both are closed.

- **One chunk a run.** Each run takes one chunk from the front of the list,
  as many photographs as the cache's build budget lets it make at once
  (`PhotographCache::builds_that_fit` of the photograph at the front: as many
  as `reserve_builds` would grant from an empty count, at least one and at
  most the rayon pool's size), calls `get_many` on them on its job thread,
  which makes their mipmaps, and ends. `AppState::drive_build_mipmaps`,
  called in the frame where the other quiet sources are driven, after the
  proposal's job and before the evaluation, queues the next run while the
  list is not empty, so `QuietRank` decides between chunks: a quiet task
  ahead of it waiting in the fast queue starts before the next chunk rather
  than after the whole list.
- **No node.** The task is queued on no node (`start_quiet_task` takes the
  node as `None`), since the photographs the list holds may belong to any
  node, and its work waits for none, so a slow task locking the node on
  screen does not hold it up.
- **Giving way.** A run displaced by a task someone asked for in the fast
  queue puts the photographs of its chunk whose layout is not yet known back
  at the front of the list, in their order, so the run queued again behind
  that task makes them first and no photograph a panel queued is lost.
- **What it answers.** Each photograph a run answers, made or found current,
  leaves the list's memory, so one that goes back to `Building` (a file of
  its mipmap found not current by a later read) is queued again. One it
  could not make is kept as a failed decode of the panels' reads is, with
  the file's length and modification time, so a cache of budget 0, which
  remembers no failure, is not asked to make it again on every frame; it is
  queued again once its file changes. One whose workspace file refused the
  build, as when the file broke after the photograph was queued, is kept
  as the panels' reads keep such a refusal, a workspace file error watching
  that file, and is read and queued again once it changes
  ([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md)
  § "In the viewer"). A run ends with a repaint, as every
  task's end does, which draws what it made. It also wakes the viewer once
  for each build of its chunk that publishes its photograph's coarsest
  level (`COARSEST_PUBLISHED`), so Image Detail and the 3D background draw
  that level before the run ends, though a quiet task's progress wakes no
  one.
- **The display thumbnails.** The list also records each photograph a run
  answers, made or not, and once a frame `AppState::drive_thumbnail_fills`
  takes them and starts one read on the rayon pool for each whose display
  thumbnail row a node awaits, the open having left it as the grey
  placeholder; the rows that land are filled in, and the read wakes the
  viewer
  ([multi-panel-image-browser.md](multi-panel-image-browser.md) § "Thumbnail
  loading"). The read makes and queues no mipmap.
- **Its line.** While a run is running, the quiet line says what it does
  and how far it has got, how many photographs have been answered of how
  many queued since the list was last empty, leaving out a photograph a
  close took off the list while a run had it: `quiet Building mipmaps: 3 of
  10` (§ "Quiet line").

## What the user sees

### Placement

The left column splits top to bottom. Scene keeps the top of it and a ninth tab,
`Tab::BackgroundTasks`, titled **Background Tasks** (wire name
`background_tasks`), takes the bottom at a default share of 0.28:

```
┌────────┬──────────────────┬───────────────┐
│ Scene  │    3D Viewer     │  Track View   │
├────────┼──────────────────┴───────────────┤
│Backgr. │  Image Browser │ Action Log      │
└────────┴──────────────────────────────────┘
```

It is a panel like any other: draggable, closeable, ticked in **Panels ▸
Background Tasks**, and given a home position of the left edge at 0.18 with
Scene as
its default group-mate, so re-opening it from the menu puts it back beside the
tree ([panel-layout.md](panel-layout.md) § "Home positions"). The singular
`background_task` is not an alias for it: a layout file or a wire call naming
it is refused with the unknown-panel message, which lists `background_tasks`
([panel-layout.md](panel-layout.md) § "Vocabulary").

The panel shows the photograph cache's statistics (`PhotographCache::stats`,
[core/camera/photograph-cache.md](../core/camera/photograph-cache.md)) in a
tooltip, so its budgets can be tuned on real captures
([drafts/photograph-cache-stats-tooltip-amendment.md](../drafts/photograph-cache-stats-tooltip-amendment.md)).

### A line per queue, and one phase list

```
┌ Background Tasks ──────────────────┐
│ Slow Bundle adjust dino    42.7 s x│
│ waiting Retriangulate a… bull +2  x│
│ Fast Fit track bull         0.4 s  │
│ ────────────────────────────────── │
│ dino_dog_toy-embedded    round 2/3 │
│     damping ladder          2.0 s  │
│     linearise               51 ms  │
│     normal equations        46 ms  │
│     damping ladder         ▶ 4.7 s │
└────────────────────────────────────┘
```

The panel has **one line for each queue**, slow first, led by the queue's name.
A queue that is running a task shows it in the **running form** (§ "Running"):
the operation, its node, the elapsed and Cancel, over a fill behind the whole
line that shows how far along it is (the sketches leave the fill out). An
idle queue shows the last task that finished from it in the **idle form**
(§ "Idle"), read from the record of finished tasks, or `Nothing running` when it
has run nothing this session. The items on the right of a line are laid out
first, and the operation's name and then the node's share what they leave, each
giving its whole self on hover, so a long name is shortened rather than drawn
under the elapsed. Where the two do not fit whole, the operation's name is cut
first, down to what leaves the node its whole name or 40 % of that room
(`NODE_SHARE`), whichever is less, and the node takes the rest, cut out of the
middle. The node is what says which reconstruction is busy, and the operation
is named again on the title line when it is the chosen task. **While a run builds a
cache of the workspace that it reads, its line names that in the operation's place**,
`SIFT features`, `SIFT index` or `cluster patches`, for as long as the phase of that build is open
(`panel::cache_being_built`, by the names of the phases that
[`workspace-cache.md`](../core/workspace/workspace-cache.md#the-sift-index) gives them);
the hover then reads *"Expand all track views, building its SIFT index: show its phases
below."* The phase list can be another task's, so without this only a moving bar would
show. At the default
227 px a running line once read `Slow Bundle adjust`, a 28 px bar, the elapsed
and Cancel, with no room left for `dino`; the bar has since moved behind the
line, and its 28 px are the names'. The operation's name is never cut below
its first four letters and an ellipsis (`Bund…`, `NAME_KEEPS`), however little
the node leaves it, so a narrow line still says what is running; the node
takes what is left after that, down to an ellipsis of its own, with its whole
name on hover. A stopping adjustment at 227 px once read `Slow … dino
stopping… 13.1 s`, which named nothing that was stopping. The rule is the same
on running, idle, waiting and quiet lines.

A queue running a quiet task has **one quiet line** under its own (§ "Quiet
line"). A queue with tasks waiting has **one waiting line** under that
(§ "Waiting"), for the next of them, however many wait.

One line rather than a block per queue, because the panel sits at the bottom of
the left column, about 170 px tall in a 1280 × 720 window at the default split,
and the phase table below the lines is what a reader watches. A block of four
rows per queue left the table one row there, and not the row that is running;
two lines, a separator and the title line leave it the newest stages, which a
test holds at 170 px and 190 px with a task in each queue, again with a
task waiting in each queue as well, which is two lines more, and again with a
quiet task running and a task waiting in the fast queue.

Below the lines is **one phase list**, for one task, under a **title line**
naming it and its node (`Bundle adjust on dino_dog_toy-embedded`): the task whose
name a person last clicked, while it is running or still kept, and otherwise the
slow queue's running task, the fast queue's, or the last task to finish, in that
order (`panel::chosen_task`). For a running task the title line also carries the
kernel's counts and the status line, since a queue's line has no room for
either. The counts are those of every stage still open that reported one,
outermost first and joined by ` · ` (`round 5/9 · iteration 4/60`,
`Collector::counts`), because a bundle adjustment counts its iterations within
a round and the iteration alone said nothing of which of nine rounds it was in.
**An outer count names the unit in progress, the innermost the units done.** A
kernel counts what is behind it, so a solve in its fifth round has reported
`round 4/9`; read beside `iteration 4/60` that says the fourth round is
running. So a count that is not the innermost, and whose stage has a stage open
inside it (`StageCount::under_way`, which is work on the next unit begun),
reads one more than it reported, capped at its total: `round 5/9`. With nothing
open inside it, as between rounds, it reads what it reported, `round 4/9`. The
innermost count reads as reported in every case (`panel::in_progress`), so its
number does not step between the stages of one iteration when **Detailed
timing** opens phases inside it. That holds for a lone count too, since the
collector cannot tell a detail phase from a stage: at the start of a later
round, while it retriangulates and before it reports its first iteration, the
round count is the only count and reads `round 4/9`, then `round 5/9` once the
iteration count arrives. The first round shows the iteration count
alone: the adjustment reports its round count only when a round ends, so
nothing in the viewer knows there are nine rounds until the first has
finished, and the viewer does not change what the kernel reports. The counts
are laid out first,
from the right, so they always show: whole where that takes no more than half
the line (`COUNT_SHARE`), else with every count after the first reduced to its
numbers (`round 5/9 · 4/60`), else the innermost count alone. Their hover
carries the whole of them, and where there is more than one, how to read them:
*"The outer counts name the unit in progress; the last counts the units
done."* A single count is on hover only when it is shortened. The wire's
`progress` is unchanged: the newest count, as the kernel reported it. The title takes what the status needs,
but never less than 60 % of what the counts leave, and the status takes the
rest. A title that does not fit as a
whole is the node's name alone, cut out of the middle so its start and its end
both stay (`dino_do…embedded`), because the operation is named on its queue's
line, which may have cut the node's name to a letter; the whole title is on
hover, as the whole node's name is on the queue line's. One list rather than one per queue
keeps the panel no taller than it was with one queue, and the click is a choice
the panel remembers (`AppState::background_phases_of`) rather than a mode.

The title line is drawn whenever a task is chosen, whether or not it reported
any stages. A finished task that reported none, such as an adjustment the
kernel refused before it began or a task cancelled while it waited, has no
table, so its Action Log sentence goes under the title line instead, wrapped to
the panel's width, in the error colour for a task that failed and weak
otherwise (*"Bundle adjust of dino refused: the focal cannot be released on
camera 0, …"*). For a refusal that sentence is the reason, and an empty space
under a missing title, which is what a refused adjustment once left, said
nothing about the task its queue's line marked `failed`.

### Idle

An idle queue's line is not blank. It shows the last task that finished from
that queue, greyed: its name, its node and what it cost, the cost on the right
and drawn first, so a long node name is cut rather than run under the number a
reader came back for. A task that did not run to its end says how it ended
just left of the cost: the weak word `cancelled` for one that was cancelled,
running or waiting, and `failed` in the error colour for one whose kernel
refused or whose answer could not be installed, each with the Action Log's
sentence on hover (`Bundle adjust dino cancelled 26.9 s`). Greyed and without
it, a cancelled adjustment read exactly as a finished one. The same word is
at the right of the title line when that task's phases are shown, laid out
first as a running task's count is. A word rather than a mark, because the
panel's two glyphs already mean Cancel and the open stage. Its phases are the list below when it is the chosen task,
and they are **always showing**: the Action Log hides a
breakdown behind a toggle because it has a row for every action of the session
and expanding them all would bury the list, where this panel shows one task's
and the breakdown is the main thing it has to say. A toggle here would be a
click between a reader and the thing they opened the panel for. Those phases
are the transcript the panel drew while it ran, not the entry's folded
breakdown: an operation that collapsed into a summary at the instant it finished
would be a panel that changed its mind about what the reader had just watched.
For the same reason a task whose table the panel drew while it ran keeps that
table's scroll position when it lands or stops, and goes on following its tail
if the reader had left it there, so the reader is left at the stage it ended on
rather than taken back to its first row. A finished task the panel never drew
while it ran, such as one picked by a click after it ended unseen, opens at its
first stage, where its account begins.
A queue that has run nothing says `Nothing running` and no more.

### Waiting

A waiting task's line is led by the weak word `waiting` where a queue's line
has the queue's name, then the operation and its node, cut as a running line
cuts them, and a cancel button at the end, *"Take it out of the queue before it
starts."* on hover, which is live whatever the operation: taking a task out of
its queue stops it, whether or not its kernels poll the flag. Cancelling it
removes it from its queue at once and writes the Action Log row
*"{operation} of {label} cancelled before it started"* (§ "When it finishes").
A waiting task has no phases, so its name does not pick the phase list.

**One waiting line per queue, however many wait.** The line names the queue's
next task; when `k` more wait behind it the line carries `+{k}` before the
cancel button, and the `+{k}`'s tooltip names them in order (`Also waiting, in order:
Refit all points on bull; Prune covered observations on kerry_park.`). A line
per waiting task would push the phase table out of a 170 px panel after two or
three of them, and the table is what the panel is read for; with one line per
queue the worst case is two lines more than an idle queue's, which a test holds
at 170 px with four tasks waiting. The tasks behind the next one reach the
line one at a time, as each ahead of them starts or is cancelled, and every
one of them can be cancelled from the wire meanwhile
(`cancel_background_tasks`).

### Quiet line

```
┌ Background Tasks ──────────────────┐
│ Slow Bundle adjust dino    42.7 s x│
│ Fast Fit track bull         0.4 s  │
│ quiet Live evaluation bull: pt3d_… │
```

A running quiet task's line is led by the weak word `quiet` where a queue's
line has the queue's name, then its operation and its subject (for an
evaluation the node and the item, or the node and `viewed` with the viewed
point; for a proposal's job the node and the camera, `bull: camera 1`), all
dim, with no
fill, no elapsed and no Cancel: the viewer started it, and it stops by itself
whenever someone asks for a task, so there is nothing to wait on or to stop. A
quiet task runs only while its queue runs nothing someone asked for, so the
queue's line above it is in its idle form, showing the last task someone asked
for that finished from it. It has no phases the panel shows, so its name does
not pick the phase list. Quiet tasks waiting are neither named nor counted on
the waiting line. A quiet task queued on no node, *Build mipmaps*, has no node
to name, so its line is `quiet` and its label, which says what it does and
how far it has got: `quiet Building mipmaps: 3 of 10` (§ "Build mipmaps").

### Running

```
┌ Background Tasks ──────────────────┐
│ Slow Bundle adjust dino    42.7 s x│
│ Fast Nothing running               │
│ ────────────────────────────────── │
│ dino_dog_toy-embedded    round 2/3 │
│     damping ladder          2.0 s  │
│     linearise               51 ms  │
│     normal equations        46 ms  │
│     damping ladder         ▶ 4.7 s │
└────────────────────────────────────┘
```

`x` stands for the close glyph Cancel is drawn as; the button is named
`🗙 Cancel` in `get_widgets`. The fill behind the running
line, which the sketches leave out, lies under the text, here at 61 %:

```
│ Slow Bundle adjust dino    42.7 s x│   the line's text, on top
│▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▏             │   the fill behind it, and its edge
```

The table is scrolled to its end, because that is where the operation is.
Earlier rows are above it, and none of them is a summary of another:

```
│ gather arrays          2 ms  │
│ • 85 images, 21009 points, … │
│ residuals before      10 ms  │
│   • median 1.014 px over 39… │
│ solve              ▶ 42.6 s  │
│   • 3 rounds, trim 50/12/4 px│
│   round            ▶ 21.4 s  │
│     linearise         48 ms  │
│     normal equations  44 ms  │
│     damping ladder    1.8 s  │
│     linearise         51 ms  │
└──────────────────────────────┘
```

- **The name and the node** are the operation and the label it runs on, so a
  glance says what the window is busy with. The title line above the phases
  repeats both for the chosen task, where there is room for more of the node's
  name.
- **Progress** is a fill behind the task's whole line (`panel::fill_shape`),
  from its left edge to the reported fraction of its width, when anything
  underneath reports a count, with the kernel's own counts and units
  (`round 2/3`, or `round 2/3 · iteration 4/60` while a round is open) on the
  title line and on the elapsed's tooltip. It is drawn first, into a place in
  the paint order kept before the line's widgets, so the queue's name, the
  operation, the node, the elapsed and Cancel lie on top of it. The fill is
  the theme's selection colour (`fill_color`) at 72 % in the dark theme and
  70 % in the light one, with a 1.5 px line of the selection's stroke colour
  at its leading edge, light in the dark theme and dark in the light one, so
  the end stands out from both sides of it. Both come from the frame's
  `Visuals`, which follow the system's dark or light theme. **The opacities
  are set by contrast**, computed as the renderer composites, in linear light
  over the panel, and compared by WCAG relative luminance: each is about the
  least that puts the fill at 1.6 : 1 or more to the bare panel, which is what
  reading a fraction at a glance takes, while strong text over it stays above
  7 : 1. In egui's default visuals the running fill is 1.64 : 1 to the dark
  panel (about (9, 67, 93) on (27, 27, 27)) and 1.66 : 1 to the light one
  (about (171, 198, 222) on (248, 248, 248)); strong text over it is 10.5 : 1
  and 11.9 : 1, and the edge 7.6 : 1 and 4.7 : 1 to the fill. The selection
  colour is pale in the light theme, so no opacity of it reaches much past
  1.66 : 1 there. A first tuning at 35 % drew (20, 41, 51) on the dark panel,
  1.14 : 1, from which a fraction could not be read. **The line's dim texts
  are drawn in the ordinary text colour while it runs**, the node, the
  elapsed and `stopping…`: egui's weak text is only 2.35 : 1 to the bare dark
  panel and 2.17 : 1 to the light one, so no visible fill could leave it at
  3 : 1, while the ordinary colour stays at 3.1 : 1 over the dark fill and
  4.6 : 1 over the light one. A test computes all of these from
  `Visuals::dark()` and `Visuals::light()` and holds them to those minimums.
  It replaced a
  28 px bar inline on the line, which was too small to read a fraction from
  and took 28 px from the names. When nothing reports a count, a band 30 %
  of the line wide slides across it once every 2.4 s in the same tint,
  repainted with the elapsed, the open phase being the marked row of the
  table; with egui's animations off (`animation_time` 0) it stands at the
  middle. The chosen task's line is outlined in the selection's stroke colour
  rather than having its name drawn selected, as an idle line's is, because
  its fill is the selection's colour already and the two would run together.
  Waiting, idle and quiet lines have no fill. The fill is a statement about how much of the work is behind you, never a
  prediction of when it will end: it moves only where a stage reports a count
  with a known total or a fraction, or where the caller of a stage that reports
  nothing reports the end of that stage's share. The end of a phase moves
  nothing by itself ([operation-progress.md](operation-progress.md) § "What the
  weights are, and are not").
  Nothing interpolates across a silent stage, and there is never a synthesised
  percentage, because a bar moving at a rate nobody measured makes a promise
  about the finish.
- **The status line** is the one thing the operation says it is doing right now,
  replaced as often as it likes: a file name inside a loop over images, the
  member being refined. It is live state and is never kept in the Action Log
  entry, because once the entry exists the answer is "finished"
  ([operation-progress.md](operation-progress.md) § "Status is not a message").
  It sits on the title line between the title and the count, because it is the
  words for the same thing the count counts, cut to what the title leaves with
  the whole of it on hover. The sketch above has none because the bundle adjustment sets none, and
  it is absent rather than blank when an operation says nothing.
- **Elapsed** counts up from the instant the operation started, which is the
  number the person is actually watching. A frame is asked for every 100 ms so
  that it keeps counting through a stage that reports nothing.
- **Cancel** is present always, one per running task, drawn as egui's close
  glyph (🗙) at the end of the task's line with *"Ask the operation to stop."* as
  its tooltip, and enabled only when the operation can be cancelled, with a
  tooltip saying so when it cannot. The alternative, hiding
  the button, leaves the reader wondering whether they missed it.
- **Stopping.** A cancel asks; the operation stops at its next check of the
  flag, which is about half a second into a check on dino's bundle adjustment
  and longer for a kernel that checks rarely. From the request until the task
  lands (`BackgroundTask::stopping`), its title line shows `stopping…` where
  the status was, keeping the count, and its Cancel button is disabled with
  *"Asked to stop: it stops the next time it checks whether it should."* as
  its tooltip. Its line's fill turns grey, the ordinary text colour at 42 % in
  the dark theme and 45 % in the light one, which is 1.64 : 1 and 1.70 : 1 to
  the panel (about (62, 62, 62) and (192, 192, 192)), with strong text over it
  at 10.5 : 1 and 11.7 : 1 and the line's other text at 3.1 : 1 and 4.5 : 1:
  as easily seen as the running fill and told from it by its hue. A first
  tuning at 20 % of the weak colour drew (33, 33, 33) on the dark panel, which
  could not be seen. It
  stops: a measured fill holds at the fraction it reached, with no leading
  edge, and a band covers the whole line, still. The line also shows the
  word `stopping…` before the elapsed where the word leaves the names what
  they would have without it, the operation's first letters and the node's
  share; where it does not, the grey fill, the title line and the tooltip say
  it. The names are what say which task is stopping, so it is the word that
  gives way.
  Without it the line looked as it had before the click, and a reader could not
  tell the click had registered. On the wire the same state is `cancelling:
  true` (§ "On the wire").
- **The phase table** is the live form of what the Action Log entry will hold.
  Completed phases show their cost, the open one is marked and shows the time it
  has been open so far, and phases that have not started are not shown, because
  the panel does not know they are coming. It shows whichever level of timing is
  running, so ticking **Detailed timing** before starting a long operation is
  how somebody watches a kernel's internals
  ([operation-progress.md](operation-progress.md) § "Two levels").
  **Nothing folds here, and no two things are ever combined into one row.**
  Each run of a stage is its own row with the cost that run took and the note
  that run gave, each message is its own row, and two runs that said different
  things say both, separately. This is the opposite of what an Action Log entry
  does with the same events, and deliberately so: an entry is read afterwards
  and answers where the time went, for which `round x2` with the ends of its
  note joined is the right summary. A reader watching is asking what the viewer
  is doing now and what it has done so far, and a summary of something they can
  watch unfold tells them less than the thing itself. The entry stays the
  summary of exactly what the panel showed, with every run counted in the row it
  folds into and the costs adding up.

  The table is therefore a log rather than a table, and a long detailed
  operation writes a lot of it: a three-round, sixty-iteration adjustment with
  **Detailed timing** on opens `linearise` and its two siblings five hundred and
  forty times, and every one of those is a row. **Nothing caps it.** The Action
  Log entry is cut at `ActionLog::DETAIL_EVENTS` and so is the wire's reply
  (§ "On the wire"); this is the one of the three views that keeps the whole
  operation, because it is the one a reader goes to in order to watch the whole
  operation. It is virtualized on a uniform row height, as the Action Log's list
  is, so what keeping everything costs to draw is the rows in view rather than
  the rows recorded. The table **follows its tail**: the stage that is running
  is the newest row, and this panel is narrow enough that the stages which
  finished first fill it. Without that, a 102 second solve showed `gather
  arrays`, which
  cost 2 ms, for the whole of it, and the reader had to scroll to find out what
  the viewer was doing. It holds still the moment the reader scrolls up, and
  follows again when they return to the bottom, which is the Action Log's rule
  for its own list. On Windows a precision touchpad reaches it only because
  DirectManipulation's pan is fed back in as a `Point`-unit wheel event
  (`crate::platform`): DM claims the contacts for the whole window, so no
  `ScrollArea` sees a wheel of its own. That path carries no behaviour, which is
  why the tail rule reads the same under a touchpad as under a mouse.
- **A row too wide for the column is truncated and says the whole of itself on
  hover**, as an Action Log detail row does. The panel is a fraction of the
  window's width, so that is the common case here rather than the rare one, and
  it applies to the node's label on the idle row as much as to a stage's note.
  The cost is reserved before the names are drawn: a long label would otherwise
  push the number off the panel, and the number is what a reader came here
  for.

### What the rest of the viewer does meanwhile

Everything that reads the scene keeps working. The node shows the version at its
cursor, which is the value the worker was handed and which nothing is mutating,
so orbiting, selecting, opening Track View and taking a screenshot all behave
exactly as they do when nothing is running. Opening a file is itself an
operation, and runs from the fast queue (below).

What is refused is anything that would change a node a locking task is running
on or waiting to run on. An edit, an undo, a redo, a history jump, a save or a
close of that node is refused with *"{label} is busy: {operation} is still
running."*, or *"{label} is busy: {operation} is waiting to run."* while the
task waits. Other nodes are untouched and remain fully editable, and a task in
either queue can be started on them. The busy node's Edit menu items are
greyed with the same sentence as their tooltip, so the refusal is visible
before it is provoked, and the Scene tree marks every node a running or
waiting task holds.

**Each queue runs one task at a time** (§ "Two queues"), and a second started
in the same queue waits. An open runs from the fast queue, so `File > Open...`
is never greyed: an open started while the fast queue runs another task waits
behind it, and one started while a slow task such as a bundle adjustment runs
starts at once.

Quitting while operations run or wait abandons them. The result would have nowhere to
land, and a viewer that refuses to close is worse than a solve that has to be
run again. Refusing a *node* close is a different matter and does happen, which
means `close_node` and `close_all` return a `Result`: a close that cannot be refused cannot be one of the operations
`busy_refusal` covers.

**A job that panics reports a failure.** It cannot be detected by the channel
disconnecting, because the collector the worker and the panel share holds a
sender of its own and the channel therefore stays open; so the worker catches
the unwind and sends `Failed` itself. Without that a panicking kernel would
leave an operation that never finishes, a panel that never clears and a node
that stays busy for the session.

### When it finishes

The finished value arrives on the channel with its row map and the sentence the
edit would have recorded. On the next frame the GUI thread pushes the version,
moves the selection forward through the map, and writes exactly the Action Log
entry the synchronous edit writes today, with the worker's phases attached to
it. Its queue's line in the panel drops back to its idle form showing that same
operation, or, when a task was waiting in that queue, shows the next one
running: it starts in the same poll, after the landed task's row is written.
A quiet task lands with none of this: its answer went to its source, and it
writes no entry and leaves no record (§ "Quiet tasks").

The entry's actor is whoever asked for the operation, not the viewer: an agent
that started a solve is the actor of the version it produced, however many
minutes later it lands.

Its **cost covers the whole operation**, not the frame that pushed it, and its
detail is what the worker reported. Both arrive through one call,
`ActionLog::record_done(kind, started, text, detail)`
([operation-progress.md](operation-progress.md), "The Action Log's side"): the
entry is written now, its cost is measured from an instant already past, and it
settles on the frame that draws the result as every other entry does. Without
the start instant a two-minute solve would report the six milliseconds of the
frame that installed it, which is the sort of number that discredits a whole
column.

A **cancelled** operation writes a failed entry, *"{operation} of {label}
cancelled"*, and pushes no version. A **failed** one writes the refusal the
kernel returned, as the synchronous edit does. A task **cancelled while it
waits** never runs: it is taken out of its queue at once, writes the failed
entry *"{operation} of {label} cancelled before it started"* under the actor
who asked for it, costing nothing, and goes into the ring of finished tasks
(§ "Rust API") with that sentence as its outcome, so a call holding its id is
answered. A waiting task whose worker thread cannot be spawned when its turn
comes ends the same way, with the spawn's refusal as its row, and the one
behind it is started.

**The cost runs from when the task started, not from when it was queued.** A
task that waited a minute behind a bundle adjustment and then ran for a second
costs a second in its row: the row is the cost of the work, and the wait was
the other task's. `started` is taken before the task's worker thread is
spawned, not after: a worker can begin its first stage before the spawn
returns, and a cost measured from an instant after that would be shorter than
the stages its own breakdown names.

Both are timed from `started` like a successful one, and both keep what the
operation reported before it stopped. A solve cancelled seventeen seconds in
spent those seventeen seconds, and a row costing it at the milliseconds of the
frame that collected the answer is the number the paragraph above warns about,
whichever way the operation ended. The elapsed is not repeated in the sentence
for the same reason: the cost column already carries it, and two spellings of
one number can only disagree. Keeping the breakdown is what makes a cancelled
solve informative rather than merely abandoned, since it shows the round it
reached and the median it had got to by then.

Nothing is logged when an operation is queued or *starts*. The log records
outcomes, not intentions ([action-log.md](action-log.md)), and what is running
or waiting is what the panel is for.

## Which operations go to the background

The rule is cost, not kind. A point edit is microseconds of work; sending it to
a worker would add a thread hop and a frame of latency to an operation that has
neither today, in exchange for nothing. So:

- **Point edits stay synchronous.** Delete point and move camera.
- **Bulk edits go to the background.** The bundle adjustment is the one that
  takes it, being the operation that froze the window for minutes. The
  `sift_files` -> `embedded_patches` conversion takes it too: it reads a `.sift`
  file per image, twice over under the default sizing policy, so its cost grows
  with the image count rather than with anything the frame can absorb. The
  resection takes it as well, at 838 ms with its files there and minutes when it builds
  them.

**Opening a file goes to the background** for the fill-in rather than for the
read. Measured, an open of the 45 MB dino set spends **141 ms** on the read and
the derived-index build; what can make an open long is a file that carries no
thumbnails or no patch bitmaps, whose columns the open builds for display before
the node appears (§ "Opening a file"). A decode of every photograph and a render
per point is work of the size of an adjustment, and belongs where one runs.

The **materialisation** an edit performs before calling a kernel is the one
plausible further adopter: it is a pure function over a value nothing else
holds, so it fits the mechanism without extending it. Whether it is worth
anything is unmeasured, and now measurable: it has a `materialise` phase, and a
reader can settle the question from the Action Log before anybody writes the
code.

## Opening a file

`File > Open...`, files dropped on the window, a path on the command line and
the MCP `open_reconstruction` tool all start one
[`Operation::OPEN`](../../crates/sfm-explorer/src/background/mod.rs) task,
through `AppState::start_open` (the tool) or `AppState::open_files` (the menu,
a drop and the command line, which write a failed row of their own for each
path the tool would refuse and open the rest). Both live in
[state/open.rs](../../crates/sfm-explorer/src/state/open.rs). An open started
while the fast queue runs another task waits behind it.

A drop is the same request as the dialog's pick. Winit reports each file of a
drop as a `WindowEvent::DroppedFile` of its own; the event loop keeps them, and
the next frame hands them all to `AppState::open_dropped`, which passes them to
`open_files`. So the `.sfmr` files of one drop are one task, read in the order
the window system reported them, and a photograph or a directory dropped with
them is refused on a row of its own, in the words below. Nothing is drawn while
files are dragged over the window: the pointer the system shows is the only
feedback before the drop, and the drop's task row, or its refusal, is the
feedback after it. Winit reports drops on Windows, macOS and X11; it reports
none to a window under a Wayland session, so there a drop does nothing.

A path the read is not meant for is refused before the task starts, by
`refused_before_read`, since a person who gives the viewer photographs or a
folder of them is better told what it opens than shown the reader's ZIP error:

- a missing path, with the system's error;
- a directory, with "it is a directory. SfM Explorer opens .sfmr reconstruction
  files, and it holds {n}: {names}.", naming the first three `.sfmr` files
  directly in it, sorted, and "and {k} more"; or, when it holds none, "and it
  holds none." followed by how to make one from the photographs in it: "To make
  one from the photographs in {dir}, run \`sfm ws init {dir}\` and then
  \`sfm solve --incremental {dir}\`." (a solve extracts the features it
  needs, so `sfm sift --extract` is not a step of its own). When `{dir}` is
  in a workspace, found as `sfm solve` finds one (`find_workspace_for_path`,
  the closest ancestor holding `.sfm-workspace.json`), the sentence names
  only the solve, since `sfm ws init` refuses a directory that is a workspace
  or is inside one. `{dir}` in a command is as it is when it holds only
  letters, digits and `-_./:+,=@%`, and in double quotes otherwise, so a path
  with a space stays one word, and a Windows path is always quoted, since Git
  Bash drops an unquoted backslash. Double quotes do not stop bash or
  PowerShell from expanding `$` or a backtick, bash from expanding `!`, or
  cmd from expanding `%NAME%`, so a path holding one of those may still be
  expanded;
- anything else that is not a file, with "it is not a file";
- a file whose extension is not `.sfmr`, in any case, and whose first four
  bytes are not a ZIP local file header, such as a photograph, with "it is not
  a .sfmr reconstruction file, which is what SfM Explorer opens." followed by
  the same sentence for the photographs in its directory, which is `.` for a
  bare file name given on a command line run in that directory.

Each refusal starts "Failed to load {path}: ". A file named `.sfmr`, and a ZIP
archive under another name, go to the reader, so a damaged reconstruction file
is refused with the reader's own error, which names the file, once the task runs:
"Failed to read '{path}': {what is wrong}".

**An open locks no node.** The node it makes does not exist until it finishes,
so `BackgroundTask::node` is `None` for it and every loaded node stays editable
while it runs. Its label, for the panel, the refusals and the handle, is the
file's stem, or `{n} files` for several paths. It runs from the fast queue, so
a file can be opened while a bundle adjustment runs, and an open started while
a bench step runs waits for it.

Several paths are one task, read in the order given, each under an equal share
of the bar. Each file's stages sit under a phase `open` of its own:

| Stage | Runs when | Reports |
|-------|-----------|---------|
| `read`, `derive`, `keypoints` | always | `SfmrReconstruction::load`'s own stages and notes; `keypoints` reads a `sift_files` file's `.sift` positions when it carries no inline keypoint column (a version 16 file written without it), with a count of `images`, and notes `not filled: {reason}` when a `.sift` is missing or does not match |
| `thumbnails` | the file carries no thumbnail column | a count of `images`; note `{a} from .sift files, {b} from photographs, {c} placeholders`, with `, {w} awaiting their mipmaps` when any out-of-core photograph's mipmap is not current, whose row is the grey placeholder until *Build mipmaps* has answered it (§ "Build mipmaps") |
| `patch bitmaps` > `decode photographs` | the file has patch frames and inline keypoints but no bitmaps | a count of `images`; note `{k} of {n} read`, with `, {r} reused from the cache` when the cache already held any and `, {m} mipmaps made` when the call made any |
| `patch bitmaps` > `render` | the same | a count of `patches`; note `{P} patches at {R} px` |
| `patch bitmaps` > `read regions` | the same | note `{a} region pyramids assembled, {u} reused, {t} reads on tiles`, the counts of the render's region pool |
| `mipmaps` | an image's photograph is in a workspace whose file can be read | a count of `photographs`; note `{k} of {n} photographs need their mipmaps made`, the out-of-core ones whose mipmaps are not current, which go on *Build mipmaps*' list (§ "Build mipmaps") |

The file's share of the bar splits 1 : 9 between the read and the rest, and the
rest 1 : 8 : 0.5 between thumbnails, bitmaps and mipmaps, a stage the file does
not need taking a weight of zero. The `mipmaps` stage runs after the
bitmaps, whose reads make the mipmaps they need; a thumbnail row the
`thumbnails` stage left awaiting a mipmap that the `mipmaps` stage then finds
current is filled in by the open, read from the coarsest mip level file, since
no run of *Build mipmaps* will answer it. The thumbnail rows come from
each image's verified `.sift` first and its photograph second
([multi-panel-image-browser.md](multi-panel-image-browser.md) § "Thumbnail
loading"). The bitmaps are the render `sfm xform --add-patch-bitmaps` runs,
`render_patch_cloud_bitmaps`, through `render_patch_bitmap_column`: each point
from the reference observation the file stores for it, and a point the file
stores at `-1` from the reference-view rule's pick (a zero row, and `-1`, where
the rule finds no eligible view). The tiles are `R × R` at the patch
surface's resolution where the file holds a patch surface, since the bitmap
shares the height field's texel grid, and at 24 otherwise; the bench then runs
at that resolution, the edge of the value's bitmaps. The
render returns the reference each row is the tile of; the open puts a pick it
made for a point at `-1` into the value's references, marked
`PointSet::display_only_references`, so Track View marks the row the display
bitmap is the tile of.
It runs over every photograph that decodes at its camera's
size; one that does not is left out of every patch's views, as is one of
another channel count than the first kept, since the rule compares a point's
views with each other (the cache decodes every file to RGB, so only a
photograph a caller put in the cache can differ). A read of a
photograph the render was handed that fails, such as one of a pyramid that a
caller put in the cache holding only part of a level, fails the file's open
with `Failed to render the patch bitmaps of {path}: a photograph could not be
read: {why}`. The photographs are
read through the viewer's photograph cache
([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md)), so
the panels and later steps find them decoded, and opening the same file again
reads them from the cache rather than from disk.

**Where the filled columns live.** The thumbnails are display data on the node
(`DisplayThumbnails`), never in the value. The patch bitmaps go into the value,
marked `PointSet::patch_bitmaps_for_display`, because every reader of bitmaps
looks there: the bench fit and commit, every edit that selects or reorders
rows, Track View and the renderer. A column held beside the value would need
each of those row maps carried out a second time. The mark keeps the column out
of `to_sfmr_data`, so no save writes it and no content hash covers it, and a
save writes the file's `-1` for every display pick, so the
value keeps the content hash of the file it was read from, which is what every
point id is minted against ([saving.md](saving.md)).

The worker ends with `Finished::Opened`, one `OpenedFile` per path, and the GUI
thread appends them as nodes in order (`AppState::append_opened`) under a phase
`append nodes` at depth 0. The entry is `Opened {label} from {path}`, several
files joined with `; `, under the actor who asked. A file that could not be read
is a failed row of its own; an open of one file that could not be read ends as
the task's failed entry, so one failure is one row.

## Loading demo data

*File > Load Demo Data...* and the viewer's `--demo` start one
[`Operation::LOAD_DEMO_DATA`](../../crates/sfm-explorer/src/background/mod.rs)
task, through `AppState::start_load_demo` in
[demo_data.rs](../../crates/sfm-explorer/src/demo_data.rs). It writes the demo
scene ([../drafts/demo-scene.md](../drafts/demo-scene.md)) as a
workspace in a temporary directory and opens it from there, so the node is an
opened file like any other: it has a path, a workspace and photographs, and it
saves as any node with a file does ([saving.md](saving.md)).

**The number of points.** The dialog's *Number of points* box takes 300 to
10,000 and starts at `DemoSceneOptions::DEFAULT_POINT_COUNT`, 513, the default
scene's count; `--demo` loads at the box's value. The number is mapped through
`DemoSceneOptions::for_point_count`, which scales the scene's two point
spacings, so the scene keeps a count near the number and not equal to it.
Below about 250 the face spacing passes twice the patch half-extent and the
scene's measurement is left out, and 10,000 points keep the patch bitmap render
to about a second.

**The task.** Like an open it makes a new node, so it locks none and runs from
the fast queue, behind an open started before it; its label is `demo`. Its bar
splits 1 : 2 : 1 between the render, the write and the open, with the phases
the calls it makes report: `render` (rows) and `encode` (images) from
`DemoScene::render`, `points`, `patch bitmaps` and `write` (files) from
`DemoScene::write_workspace`, and the phase `open` of § "Opening a file", whose
`thumbnails` and `patch bitmaps` stages do not run, since the written file
carries both columns. It is cancellable: each of those calls polls the flag,
and a cancelled load appends no node. It ends with `Finished::DemoLoaded`,
which the GUI thread appends as an open's file under a phase `append nodes`,
with the row `Loaded demo data: {kept} points, for {asked} asked for, from
{path}`: the counts before the path, which in the temporary directory is long
enough to push anything after it out of view, and the path last, as the open's
`Opened {label} from {path}` ends with it. A render or write that fails ends the task with `Failed to load demo
data: {why}`.

**Where the workspace goes.** Each load writes its own directory in the system
temporary directory (`std::env::temp_dir()`), `sfmtool-demo-<process id>-<n>`,
with `n` counting this viewer's names from 0; a second load does not reuse the
first's directory, since the first node may still be open. The directory is
claimed on the GUI thread before the task starts (`DemoWorkspaces::claim`):

1. the lock file beside it, `sfmtool-demo-<process id>-<n>.lock`, is created
   (or opened, when an ended viewer of the same process id left it) and locked
   with `std::fs::File::try_lock`, and the viewer holds that lock while it
   runs. The operating system releases a lock when its process ends, however it
   ends;
2. a `try_lock` that fails, because another viewer's sweep holds the lock for
   the moment it looks at the file, moves on to the next `n`;
3. a lock file that is gone once the lock is taken, because a sweep deleted it
   between its creation and the `try_lock`, moves on to the next `n`, since a
   lock on a deleted file guards nothing;
4. a directory already under the name, left by an ended viewer of the same
   process id, is deleted.

The task then writes the directory. **At exit** the viewer deletes each of its
directories and then each lock file, deleting a lock file while it still holds
its lock (`DemoWorkspaces`'s `Drop`, as the viewer drops its state). A file
saved inside a temporary workspace is deleted with it. A directory that cannot
be deleted, such as one a task still writing at exit holds open, is left for
the next sweep.

**The sweep at start.** Before anything is loaded, the viewer looks in the
temporary directory for names of the form `sfmtool-demo-<digits>-<digits>`,
with and without `.lock` (`demo_data::sweep`, which takes the directory as a
parameter):

- a lock file whose lock the sweep can take belongs to an ended viewer: the
  sweep deletes the directory of the same name and then the lock file, while
  it holds the lock;
- a lock file whose lock the sweep can take and that has no directory beside
  it may be one a viewer has just created and not yet locked, so the sweep
  deletes it only when it was last modified before the sweep started, and
  otherwise leaves it to a later sweep;
- a lock file whose lock is held, by a running viewer, is left with its
  directory;
- a directory with no lock file beside it has no owner, since an owner creates
  its lock file first and deletes it last, and is deleted.

The process id in a name only keeps two running viewers' names apart; it does
not decide whether the owner is alive, since the operating system reuses
process ids. Nothing the sweep cannot open, lock or delete is an error; it is
left for a later sweep.

## Reporting progress

The channel from a worker to this panel is
[operation-progress.md](operation-progress.md)'s `Progress`: one parameter the
kernel takes, carrying phases, messages, progress counts and the cancel flag.
The worker builds it over a collector the GUI thread shares, so the panel reads
what has been reported by locking that collector each frame rather than by
receiving it. Nothing about a phase or a message crosses the channel below; the
channel carries only the fact that something changed, and at the end the value.
The worker runs the job under `report_photograph_reads`, so with *Detailed
timing* on, an operation that read photographs ends with what its reads cost,
the rows `photograph reads` and `photograph cache`
([operation-progress.md](operation-progress.md) § "A tally is not a phase").

**How much a given kernel reports is its own business**, and a kernel that
reports nothing still works: it is one phase, named by the caller, with the
sliding band behind its line. The panel is finished when it can draw phases,
messages, a count and the band; each kernel then decides how much of that it
fills in.

`bundle_adjust` fills in most of it. It counts its passes against the pass limit
and its LM iterations against the budget, so its line's fill is measured rather
than the band, and it polls the cancel flag between rounds, between iterations and
inside each rung of the damping ladder, so Cancel is live ([operation-progress.md](operation-progress.md)).

`to_embedded_patches` fills in the phases, the count and the fraction: `patch
frames`, `read keypoints` and `assemble` from the core conversion, then `patch
bitmaps` with `decode photographs` and `render` beneath it. The frame build has
its own passes nested under the first stage, with one count per image under
each of its two `.sift` walks and a fraction reported every two-hundredth of
the way through each pass over the points and the observations. The bitmap
stage uses the same render-only pass as the open, but its column belongs to
the new version and is saved rather than marked for display only. Unreadable
or wrong-sized photographs are left out; if none can be read, the conversion
still succeeds without bitmaps. The conversion and bitmap stages share the
bar equally. Both poll for cancellation, which the job turns into
`Finished::Cancelled`.

`Refit all points` reports `decode images`, then `materialise` where the node
has pending point edits, then the core refit's `measure noise`, `fit points`
(which counts the points and sets its fraction), `write back` and `read
regions`, whose note counts how the run's reads reached their pixels
([bench.md](bench.md) § "The two steps that read photographs",
[edits/refit-all-points.md](edits/refit-all-points.md)). It polls the flag
on either side of the decode, between the photographs, and, inside
`sfmtool_core::bench::refit_points`, in front of each stage and of each point's
fit, and turns `RefitPointsError::Cancelled` into `Finished::Cancelled`. A
photograph that cannot be read fails it in its `decode images` phase.

`Expand all track views` reports, all from inside the run of its op, `find the SIFT
index` and what is built of the index where its settings ask for it, the same
`decode images`, of every image of
the node, and `materialise`, then `expand track views` (which counts the
points and sets its fraction), `write back` and the same `read regions`
([edits/expand-all-track-views.md](edits/expand-all-track-views.md)). It
polls the flag in the same places, the core polling inside
`sfmtool_core::bench::expand_track_views` in front of each stage and of each
point and inside the point's steps, and turns the op's
`OpError::Cancelled` into `Finished::Cancelled`. A photograph
that cannot be read fails it in its `decode images` phase. A run that adds
no observation lands as `Finished::RanOp`, as one that adds some does, and makes a
version of the same reconstruction, with its pending edits merged where it has any.

`Fill surface gaps` reports the same `decode images` and `materialise`, all from
inside its op's run, then
the core run's `find sites` (which counts the candidate pairs),
`measure fill-ins` (which counts the sites and sets its fraction),
`write back` and the same `read regions`
([edits/fill-surface-gaps.md](edits/fill-surface-gaps.md)), with the core
run's `colour test` before `measure fill-ins` over a value whose colour model
calibrates an image. It polls the flag
in the same places, the core polling inside
`sfmtool_core::bench::fill_surface_gaps` in front of each stage and of each
site's fill-in and inside the steps that measure one, and turns the op's
`OpError::Cancelled` into `Finished::Cancelled`. A photograph
that cannot be read fails it in its `decode images` phase. A run that writes no
fill-in lands as `Finished::RanOp`, as one that writes some does.

`Build patch cover` reports the same `decode images` and `materialise`, all from
inside its op's run, then the core run's `read starts`, `measure patches` (which counts
the points that are decided and sets its fraction), `render patches` and the same `read
regions` ([edits/build-patch-cover.md](edits/build-patch-cover.md)). It polls the flag in
the same places, the core polling inside `sfmtool_core::bench::build_patch_cover` in
front of each stage and of each batch of starts and inside the steps that measure one,
and turns the op's `OpError::Cancelled` into `Finished::Cancelled`. A photograph that
cannot be read fails it in its `decode images` phase. A run that keeps no patch lands as
`Finished::RanOp`, as one that keeps some does.

`Refine all normals` reports the same `decode images` and `materialise`, all from
inside its op's run, then
the core refinement's `refine normals` (which counts the points and sets its
fraction), `write back` and the same `read regions`
([edits/refine-all-normals.md](edits/refine-all-normals.md)), with the core
refinement's `colour test` before `refine normals` where the masked-plane
normal runs over a value that holds patch surfaces and whose colour model
calibrates an image. It polls the
flag in the same places, the core polling inside
`sfmtool_core::bench::refine_normals` in front of each stage and of each
point's step and inside the step, and turns `RefineNormalsError::Cancelled` into
`Finished::Cancelled`. A photograph that cannot be read fails it in its
`decode images` phase.

The bench's photometric steps fill in the phases and poll the same flag. A
cancelled one ends as a cancellation rather than a failure of the kernel --
`FitError::Cancelled`, `StageError::Fit(FitError::Cancelled)`, `SearchError::Cancelled`,
`GeometrySearchError::Cancelled` -- and the job turns each into
`Finished::Cancelled`, so the row says the operation stopped and no version is
pushed. Geometry search reports `decode images`, `build reference`, `score
views`, `add candidates` and `read regions`; its result is installed only after
the search returns, so a cancelled search cannot leave a candidate prefix on
the bench.
`Search descriptors`, `Create track at pixel` and `Find nearby tracks` ask for the index
files before anything else, so their first phases are those of the workspace cache: `find
the cluster patches`, for the last two, and `find the SIFT index`, and `build SIFT
features`, `build SIFT index` and `build cluster patches` for what is built, each of which a
cancel stops ([../core/workspace/workspace-cache.md](../core/workspace/workspace-cache.md)).
The last two then open `index clusters`, in which the clusters are arranged for the step.
`Create track at pixel` polls on either side of the decode, and
the cascade polls in front of each
member and hands back `TrackAtPixelError::Cancelled`; a member once entered
runs to its end. Its other phases are `decode images`, one per member tried, and `read
regions`. A cancelled run puts nothing on the bench and commits nothing. `Find nearby
tracks` polls in the same places, around the decode and before each `.sift` file it
reads descriptors from, and core's search polls in front of each source and inside it,
in the far-field sweep and in front of building the tracks, and hands back
`NearbyTracksError::Cancelled`. Its other phases are `decode images`, `read .sift
files`, with a count of the files read (`image`), one per source run, with guided
matching's count of the other images and the index search's `query index` phases inside
theirs, then core's `far-field sweep` when it runs, `depth layers` and `bench tracks`,
and `read regions`. It too puts nothing on the bench when cancelled.

Every `decode images` phase reads through the viewer's photograph cache
([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md)),
counts `images`, and notes `{k} read from disk, {r} reused from the cache`, then
`, {f} read from mip level files` and `, {m} mipmaps made` when either is not 0,
then `, {u} unreadable` for a step that can do without some photographs, and
`, {w} not their camera's size` when it left out any for that, then the cache's
occupancy afterwards as `cache {x} of {y} GiB`. The geometry search
reads only the photographs of the track's own images and of the images that
could see the track's patch by geometry alone (`view_could_see_patch`, through
the heights of a measured track's surface); the rest are placeholders the
selection never samples. A photograph that cannot be read, or is not the size its
camera says, fails in this phase every step that cannot do without it
([../core/workspace/workspace-cache.md](../core/workspace/workspace-cache.md)).
A missing file fails it before any photograph is decoded. A phase that fails
has no note.

**The decode has a share of the bar, not all of it.** It counts its images to
the end of the range it is handed, and the collector never lets the fraction go
back, so a step that handed it the whole range would show a full bar from the
moment the photographs were read until the step ended. Each step splits its
range first and hands the decode one part: `Refit all points`, `Refine all
normals`, `Fill surface gaps`, `Expand all track views`, `Build patch cover` and the two
colour calibrations give it 1 part in 10 and the run over the
points, the sites or the starts, or the calibration, the other 9, since that is most of the run; the
bench's photometric steps, the geometry search, `Create track at pixel`, `Find
nearby tracks` and `Add image to tracks` split it evenly (`DECODE_AND_STEP` in
[state/edits.rs](../../crates/sfm-explorer/src/state/edits.rs), and
`READ_AND_STEP` in [normal.rs](../../crates/sfmtool-ops/src/normal.rs) for the
bench's normal steps, whose ops read their own photographs, as those of `Refine all
normals`, `Fill surface gaps`, `Expand all track views`, `Build patch cover` and the two
colour calibrations do), because a
decode the cache answers takes milliseconds and one that reads every file takes
seconds, so either half can be the longer. `Find nearby tracks` splits the half the
decode leaves again (`READ_AND_FIND` in
[bench/nearby_tracks.rs](../../crates/sfm-explorer/src/bench/nearby_tracks.rs)):
1 part in 6 to its read of the `.sift` files, which counts to the end of its range too,
and 5 to the find. It reads no `.sift` file when one is missing, and the find then has the
whole half. Within its share the find gives each of its stages one
([../core/bench/nearby-tracks.md](../core/bench/nearby-tracks.md)); the cascade
reports no fraction, so the bar stands where the decode left it until the task ends.

**A step that builds its index files first splits what the build leaves.** The workspace
cache takes three quarters of the bar for a build and none of it to find the files that are
there, and the step has the rest, which it divides as above.

## Rust API

[`crates/sfm-explorer/src/background/`](../../crates/sfm-explorer/src/background):
[`mod.rs`](../../crates/sfm-explorer/src/background/mod.rs) owns the process and
the channel,
[`panel.rs`](../../crates/sfm-explorer/src/background/panel.rs) the egui view,
[`tests.rs`](../../crates/sfm-explorer/src/background/tests.rs) the tests. Each
queue's state is a field of `AppState`, so the busy check is where every method
that would need it already is.

```rust
/// What one queue is doing. `AppState` holds two, `slow_queue` and
/// `fast_queue`. A queue with tasks waiting always has one running: the next
/// starts in the poll that lands the one ahead of it.
pub(crate) struct QueueState {
    pub(crate) running: Option<BackgroundTask>,
    /// The tasks waiting to run from this queue, the next one first.
    pub(crate) waiting: VecDeque<WaitingTask>,
}

/// A task queued behind its queue's running task and not yet started. Its
/// job is built and its node locked from the moment it is queued.
pub(crate) struct WaitingTask {
    /// The id it keeps when it starts, and in the ring once it is over.
    pub id: u64,
    pub operation: TaskDescription,
    pub node: Option<ReconId>,
    /// The node's label as it read when the task was queued.
    pub label: String,
    /// When it was queued: what a tool call's window for a direct answer is
    /// measured from (§ "On the wire"). The row's cost is measured from
    /// `BackgroundTask::started`, set when it starts.
    pub queued: std::time::Instant,
    /// Who asked, whose row it writes.
    pub actor: Actor,
    /// The work, built from the value at the cursor when it was queued.
    job: WaitingJob,
}

enum WaitingJob {
    /// A task someone asked for, which lands through `finish`.
    Asked(Job),
    /// A quiet task, which answers on its source's channel (§ "Quiet tasks").
    Quiet { source: QuietSource, rank: QuietRank, job: QuietJob },
}

/// A quiet task's work, `FnOnce(&Progress) + Send`, and what tells its source
/// it was dropped unrun.
pub(crate) struct QuietJob { /* run, dropped */ }
impl QuietJob {
    pub(crate) fn new(run: impl for<'a> FnOnce(&Progress<'a>) + Send + 'static,
        dropped: impl FnOnce() + Send + 'static) -> Self;
}

/// A long operation running off the GUI thread.
pub(crate) struct BackgroundTask {
    /// What it is, for the panel and the refusals, and what it claims about
    /// itself.
    pub operation: TaskDescription,
    /// The node it will install its answer into, and the node it locks:
    /// `None` for an open, whose node does not exist until it finishes.
    pub node: Option<ReconId>,
    /// That node's label, or the stem of the file an open reads.
    pub label: String,
    pub started: std::time::Instant,
    /// Who asked, so the entry this writes belongs to them and not to the
    /// viewer, however many minutes later it lands.
    pub actor: Actor,
    /// Which run this is, so a handle names an operation rather than merely
    /// the fact that one was running.
    pub id: u64,
    /// Where the worker reports, and where the panel reads. Shared, taken by
    /// `&`, never borrowed mutably
    /// ([operation-progress.md](operation-progress.md) § "In the viewer").
    pub collector: Arc<progress::Collector>,
    /// Set to ask the operation to stop. The kernel polls it through the
    /// `Progress` built over `collector`; one that never polls is not
    /// cancellable, and the panel says so.
    pub cancel: Arc<AtomicBool>,
}

/// One kind of background task that is not an op yet, and what it claims about
/// itself: the constant its `TaskDescription` is made from (§ "Two queues").
///
/// `cancellable` is a **declaration**, not something discovered: a kernel that
/// never polls the flag is indistinguishable from one that has not reached a
/// poll yet, so nothing can infer this. The wrapper knows which kernel it
/// calls, so the wrapper states it, and a test holds it to the claim by
/// cancelling each operation that says `true` and asserting it stops.
pub(crate) struct Operation {
    pub name: &'static str,
    pub cancellable: bool,
    /// The kind the Action Log row it ends with carries: an `Edit` for an
    /// operation that writes the reconstruction, a `Bench` for one that writes
    /// an item beside it. Stated per operation because only the wrapper knows
    /// what its answer touches.
    pub kind: Kind,
    /// The queue it runs from, and whether it locks its node (§ "Two queues").
    pub queue: QueueRule,
    pub locks: bool,
}

/// What crosses the channel, worker to GUI thread. Phases, messages and counts
/// do not: they are in the collector both sides hold.
pub(crate) enum Report {
    /// Something was reported. Carries nothing; it exists to wake the loop.
    Progressed,
    /// The operation is over, one way or another.
    Done(Box<Finished>),
}

/// How an operation ended.
///
/// Cancelled and failed are ways rather than a `Result`, because only the job
/// knows it was cancelled: the kernel is what met the flag and said so, and
/// deciding at poll time from the flag alone races a solve that finished on its
/// own between the last poll and the cancel. What it produced is one variant
/// per kind of answer: a whole reconstruction, or one item of the bench, among
/// others.
pub(crate) enum Finished {
    Produced {
        /// The next value, and the map from the input's rows to its own.
        value: SfmrReconstruction,
        map: PointMap,
        /// The version's label, and the Action Log sentence up to the serials,
        /// which only the GUI thread can know.
        version_label: String,
        text: String,
    },
    /// One bench item's next value. The document half is untouched, so there
    /// is no map and no selection to follow; a report for an item that has
    /// left the bench at the cursor is discarded with one row
    /// ([bench.md](bench.md)).
    BenchTrack {
        label: String,
        track: Box<EditableTrack>,
        version_label: String,
        text: String,
    },
    /// A track-at-pixel run: the track the cascade built, put on the bench
    /// and then committed on the GUI thread as two versions, or every
    /// member's refusal ([bench.md](bench.md) § "Create Track Here").
    TrackAtPixel(Box<TrackAtPixelRun>),
    /// A Find Nearby Tracks run: what core found near the pixel, landed on
    /// the GUI thread as one version, every usable track on the bench and the
    /// new ones committed, or as a row alone when nothing usable was found
    /// ([bench.md](bench.md) § "Find Nearby Tracks"). The row is an `Edit`
    /// when the version wrote points and a `Bench` row otherwise.
    NearbyTracks(Box<NearbyTracksRun>),
    /// A Find points run: the track table columns the cache lacked, for the
    /// document serial the job read, merged into the track table cache on the
    /// GUI thread before the query runs ([mcp-server.md](mcp-server.md)
    /// § "`find_points`"). Not a version.
    FoundPoints(Box<FindPointsRun>),
    /// A Compute colour residuals run: the residual of every view of the
    /// document serial the job read, put in the colour residual cache on the
    /// GUI thread ([colour-model-panel.md](colour-model-panel.md)
    /// § "Computing them"). Not a version.
    ColourResiduals(Box<ColourResidualsRun>),
    /// The files an open read, each with what it filled in for display or
    /// the sentence saying why it could not be read. Appended in order.
    Opened(Vec<OpenedFile>),
    /// A run of an op ([../ops.md](../ops.md) § "The surfaces"): the next value
    /// or that the input is unchanged, and the values. A version either way.
    RanOp(Box<RanOp>),
    /// The kernel ran to its end and found nothing to change.
    NoChange(String),
    Cancelled,
    Failed(String),
    /// A quiet task's job returned; its answers went on its source's channel.
    Quiet,
}
```

and on `AppState`:

```rust
impl AppState {
    /// One queue's state, quiet tasks included; the task someone asked for
    /// that a queue runs, the quiet one it runs, and the tasks someone asked
    /// for that wait in it; every running task, the slow queue's first, and
    /// every waiting task, the slow queue's first and each queue's next first.
    /// All but `queue` and `quiet_running_in` leave quiet tasks out.
    pub fn queue(&self, queue: Queue) -> &QueueState;
    pub fn running_in(&self, queue: Queue) -> Option<&BackgroundTask>;
    pub fn quiet_running_in(&self, queue: Queue) -> Option<&BackgroundTask>;
    pub fn waiting_in(&self, queue: Queue) -> impl Iterator<Item = &WaitingTask>;
    pub fn running_tasks(&self) -> impl Iterator<Item = &BackgroundTask>;
    pub fn waiting_tasks(&self) -> impl Iterator<Item = &WaitingTask>;

    /// The task with this id, waiting, running or finished, or `None` when no
    /// task has had it or its record has been pushed out of the ring.
    pub fn task(&self, id: u64) -> Option<TaskState<'_>>;
    // Waiting(&WaitingTask) | Running(&BackgroundTask) | Finished(&FinishedTask)
    pub fn running_task(&self, id: u64) -> Option<&BackgroundTask>;
    pub fn waiting_task(&self, id: u64) -> Option<&WaitingTask>;
    pub fn finished_task(&self, id: u64) -> Option<&FinishedTask>;
    /// The last task to finish, from either queue or from one.
    pub fn last_finished_task(&self) -> Option<&FinishedTask>;
    pub fn last_finished_in(&self, queue: Queue) -> Option<&FinishedTask>;

    /// Why an edit of `id` is refused right now, or `None`: a locking task of
    /// either queue running on it, or waiting to.
    ///
    /// Every method that gives a node a new version calls this first, so one
    /// sentence covers the menu's greying, the method's refusal and the wire's.
    pub fn busy_refusal(&self, id: ReconId) -> Option<String>;
    /// Every node a running or waiting task locks, with that sentence: what
    /// the Scene tree marks and `close_all` refuses over.
    pub fn locked_nodes(&self) -> Vec<(ReconId, String)>;

    /// Start `operation` on `id`, or queue it behind its queue's running
    /// task, and answer with the task's id either way.
    pub fn start_background_task(&mut self, operation: impl Into<TaskDescription>,
        id: ReconId, job: Job) -> Result<u64, String>;

    /// Why starting `operation` on `node` is refused right now, or `None`: the
    /// node's lock, for a locking operation. A busy queue refuses nothing.
    pub fn start_refusal(&self, operation: impl Into<TaskDescription>,
        node: Option<ReconId>) -> Option<String>;

    /// The body both starters share: `node` is `None` for an open. It asks
    /// the quiet tasks the task displaces to stop (§ "Quiet tasks").
    pub fn start_task(&mut self, operation: impl Into<TaskDescription>,
        node: Option<ReconId>, label: String, job: Job) -> Result<u64, String>;

    /// Queue a quiet task for `source`, replacing its waiting entry, and
    /// answer with its id, from the quiet tasks' own count. It starts at once
    /// only in an idle queue and on a node that is not locked; otherwise it
    /// waits, or is dropped. Nothing is logged.
    pub fn start_quiet_task(&mut self, operation: impl Into<TaskDescription>,
        source: QuietSource, rank: QuietRank, node: Option<ReconId>,
        label: String, job: QuietJob)
        -> Result<u64, String>;
    /// Ask the running quiet task `id` to stop, or drop the waiting one.
    pub fn cancel_quiet_task(&mut self, id: u64);
    pub fn quiet_task_running(&self, id: u64) -> bool;

    /// Start opening `paths`, in order, as one `Operation::OPEN` task.
    pub fn start_open(&mut self, paths: Vec<PathBuf>) -> Result<u64, String>;

    /// Apply every report the workers of both queues have sent.
    ///
    /// The frame asks two questions of this, not one: whether to repaint, which
    /// is true of every report, and whether a version landed, which is true
    /// only at the end and is what tells the panels to drop the caches they
    /// keep about an image set that has just been renumbered. Answering with one
    /// bool would flush every texture on every report, which during a long
    /// solve is a thousand flushes for one renumbering.
    pub fn poll_background_tasks(&mut self) -> Polled;

    /// Ask the running task `id` to stop, or take the waiting task `id` out of
    /// its queue, writing its *cancelled before it started* row.
    pub fn cancel_background_task(&mut self, id: u64);

    /// Why cancelling the task `id` is refused right now, or `None`. Never
    /// refused for a waiting task.
    ///
    /// The sentence has to exist somewhere readable, because the button carries
    /// it as a tooltip and the wire carries it as a refusal.
    pub fn cancel_refusal(&self, id: u64) -> Option<String>;
}
```

**The start functions answer with the task's id.** Each function that starts a
task for a caller (`start_bundle_adjust`, `start_bench_fit`,
`start_op` and the rest) returns `Result<Option<u64>, String>`:
the id it gave the task, or `None` when it started nothing, as
`start_bench_stage_at` does for a stage change with no effect. The id is the
task's whether it runs at once or waits, and it keeps it when it starts. A
caller reads the task it started by that id, never by asking which task is
running, because with two queues the running task may be another caller's.
`start_open`, which always starts or queues a task when it does not refuse,
answers with the id itself.

**Finished tasks are kept in a ring** of the last `FINISHED_KEPT` (16),
`AppState::finished_tasks`, oldest first, and so are the tasks cancelled before
they started, with no cost and no transcript. Each is a `FinishedTask` holding its
id, operation, label, cost, transcript and outcome, and `changed`, whether it
pushed a version of its node, and for a run of an op whether that version has
another reconstruction than the one before it: false for a run that ended in
`NoChange` and for an op's that left its input unchanged, which a run that merged
pending edits does not, as well
as for one that was refused or cancelled, which is how an edit's reply answers
`changed: false` for a run that succeeded without changing anything. For a run of
an op it holds `op_values`, the values of the whole run, which the reply gives. It
also holds `cancelled`, whether it ended because it was cancelled, while it ran or
while it waited, since the outcome is an `Err` for a cancellation and a refusal
alike; `FinishedTask::ended` reads the two as one `Ended` (`Done`, `Cancelled`
or `Failed`), which is what the panel marks a finished task with. For an open
it also holds `opened`, the first node the open made, which is what
`open_reconstruction` answers with once the open lands, and for a Find points
run `found_points`, the matched point indexes and the document serial they
were matched at, which is what `find_points` pages through. A ring rather than one
slot, because the two queues finish independently and both are polled in the
same step of the frame: a fast task could land between a slow task's landing and
the poll that reads it, and push the slow task out of a single slot. The
deferred MCP reply, Surface Tiling's wait, the Scene tree's busy marks and the
index-files status all find their task by id through `task`.

`poll_background_tasks` runs **in phase 0, before the MCP drain**. A completed
operation's version is then on screen in the frame it landed, and an agent's
call in that same frame reads the new value rather than the old one. The worker
wakes an idle event loop the way the MCP server does, with
`EventLoopProxy::send_event`; the `UserEvent` variant is unconditional rather
than behind the `mcp` feature, because the background panel is not an MCP
feature.

**Reports carry nothing, so they cannot pile up.** A worker that reports per
iteration sends a `Progressed` with no payload; the GUI thread drains whatever
is waiting, learns only that it should repaint, and reads the current state out
of the collector once. A thousand reports in a frame cost one lock rather than a
thousand repaints, and no event is ever in two places.

## On the wire

A tool that starts a background task answers **one of two ways, decided by
how long the operation takes**, not by which tool it is.

An operation that finishes within `REPLY_DIRECTLY_WITHIN` replies exactly as it
does today, with its normal result. An agent adjusting a small reconstruction
sees no change at all, and the wire break is paid only by the calls that were
already broken. One still running or waiting at the threshold replies with a
handle:

```jsonc
{
  "running": true,                          // present and true only in this case
  "waiting": true,                          // present only while it has not started
  "operation": "Bundle adjust",
  "queue": "slow",                          // the queue it runs from
  "reconstruction_label": "dino_dog_toy-embedded",
  "operation_id": 2                         // names this run, not merely "one is running"
}
```

The window is measured from when the task was queued
(`BackgroundReply::queued`), not from when it started, so a call whose task
waits past the threshold gets the handle, with `waiting: true`, rather than an
answer that takes longer than the threshold to arrive.

`open_reconstruction` is one of these. Its normal result is the reconstruction
entry of the node the open made, with `already_open` saying whether the path was
open when the call was made; the pending reply records which answer it owes as
`Answer::Opened { already_open }`, where an edit's is `Answer::Version(node)`,
`create_track_at_pixel`'s `Answer::CreatedTrack(node)`,
`find_nearby_tracks`'s `Answer::FoundNearby(node)`, `find_points`'s
`Answer::FoundPoints(page)`, the page of matched points it owes, read from the
track table cache once *Find points* has landed, and `get_colour_residuals`'s
`Answer::ColourResiduals(page)`, the page of views it owes, read from the colour
residual cache once *Compute colour residuals* has.
Its handle's `reconstruction_label` is the file's stem, the label the node
arrives with unless another node already holds it.

`running` is the discriminator, so a reader tests one field rather than sniffing
the shape. `operation_id` names *which* run, so a poll still answers about an
operation that has since finished and been replaced, and the deferred reply finds
its task by it (`AppState::task`) rather than reading whichever task is running
or finished last.

The alternative, replying with a handle always, would change the shape for every
caller including one whose solve was over before the reply was written. The
other alternative, the call as it exists, times out on any reconstruction worth
adjusting (§ "The problem"), so an agent gets an error for a solve that is going
fine and cannot tell it from one that failed.

**The threshold is a perception one.** Below roughly 100 ms a reply reads as
instantaneous; up to about a second a caller stays in flow and simply sees the
system working; past that, attention wanders and a wait wants explaining.
`REPLY_DIRECTLY_WITHIN` is 200 ms: just past instantaneous, well short of
anything anyone would call slow, so a handle comes back only for operations that
genuinely are. It is deliberately not justified by what any one reconstruction
costs, since a constant argued from a fixture ages the moment the fixture does.

**Nothing blocks to reach it.** Waiting out the threshold on the GUI thread
would trade one long freeze for a short freeze on every call. The tool starts
the operation and defers its reply through the path screenshots already use
([mcp-server.md](mcp-server.md) § "screenshot"), and each frame
the resolver sends the result if the operation has finished or the handle if the
threshold has passed, whichever is true first. A deferred reply also has to
request a repaint, or an idle viewer never reaches the clock that would answer
it.

**The timeout's own message follows what is running.** A call that times out
while operations are running names each operation and the node it is on and
points at `get_background_tasks`, since a running operation is the likely reason
the GUI thread did not answer; a call that times out with nothing running says
the viewer may be showing a modal dialog or be mid-drag. The thread composing that sentence is the
one thread that cannot ask `AppState`, since it is composing it precisely
because the GUI thread did not answer, so it reads a small shared notice,
`background::BusyNotice`, one entry per running task someone asked for, written
where a queue's running task is set or taken and nowhere else.

A read tool, **`get_background_tasks`**, reports what each queue is running,
the tasks waiting in it and the last task that finished from each, or, given an
`operation_id`, that one task whether it is waiting, running or finished. A
waiting task is reported with `running: true`, since it has not finished, and
`waiting: true`, its operation, queue, label and id, and no elapsed, fraction
or phases, since it has done no work. A running task's reply carries the
operation, its queue, the label, the seconds elapsed, `fraction` of the whole where
anything reported one, `cancelling: true` once a cancel has been asked for and
until the task lands (absent otherwise), whether it can be cancelled, the progress as `done`,
`total` and `unit` where there is one, the status, the open phase, and the
stages so far in the shape `get_action_log { "detail": true }` returns them in
([mcp-server.md](mcp-server.md) § "get_action_log"), so an agent
that reads a finished operation and a running one parses one shape. The rows are
the panel's transcript rather than the entry's folded summary, for the reason
the panel does not fold (§ "Running"): this tool answers about an operation
being watched. `get_action_log { "detail": true }` is where the summary is.
A finished task is reported from the ring, marked `finished`, in the same shape,
so one call answers both "is it done" and "what did it cost". `elapsed_s`
carries both halves of that: seconds so far while it runs, seconds in total once
it is over.

**The phase list on the wire is capped** at the size an entry's is,
`ActionLog::DETAIL_EVENTS`, with a `"{n} earlier events dropped"` row. The cap
is this reply's rather than the operation's: the panel keeps every row of the
log (§ "Running"), and what is cut here is how much of it one call carries.

It keeps the **last** of them rather than the first, which is the opposite of an
entry's cap, because this list is the panel's transcript and nothing has
collapsed the repetition in it: the first 128 rows of a long solve are its first
few seconds. An entry's first 128 rows are its shape, because the fold got there
first.

`get_scene` carries a `background_tasks` list beside `status_message`, so an
agent that already polls `get_scene` learns that the viewer is busy without a
second call, and knows not to send an edit that would be refused. Each entry is
a running task in the same shape with everything unbounded left out:
`running`, `operation`, `queue`, `reconstruction_label`, `operation_id`,
`elapsed_s` and `fraction`, and `cancelling` while a task asked to stop has
not yet stopped: a scalar a caller acts on, since a second cancel would not
hurry it. The waiting tasks follow the running ones, each
in the waiting shape above, and the list is empty with nothing running.
The phase table belongs to the tool an agent asks when it wants it, because
`get_scene` is the most-polled call on the surface and an entry that grew with
the solve would be paid for on every poll; the open phase and the status line go
with it, being narrative rather than something a caller acts on. Running and
waiting tasks only rather than the last ones too, for a second reason as well:
an entry that
outlived its operation would make a non-empty list stop meaning "the viewer is
busy", which is the one thing it is read for.

None of these reports a quiet task (§ "Quiet tasks"): a queue running one
reports `running: null` in `get_background_tasks`, and `get_scene`'s
`background_tasks` is empty while only quiet tasks run.

A **`cancel_background_tasks`** tool cancels the tasks its `operation_ids` name,
or every running and waiting task someone asked for without them, leaving
quiet tasks alone. It lists the running tasks it
asked to stop under `cancelling`, the waiting tasks it took out of their
queues under `removed`, and under `refused` each one that
cannot be cancelled, with the same sentence the button's tooltip carries
([mcp-server.md](mcp-server.md) § "cancel_background_tasks"). The singular
names `get_background_task` and `cancel_background_task` are not aliases for
them: a call to either is refused as an unknown tool.

## Testing

`crates/sfm-explorer/src/background/tests.rs`, headless, driving a fake worker
over the real channel so the tests are about the seam and not about a solver:

- A report moves the panel's progress, appends its phases, and asks for a
  redraw.
- `Done` with a value pushes exactly one version, moves the selection through
  the map, and writes one Action Log entry whose cost spans the whole operation
  rather than the frame that pushed it.
- `Done` with an error writes one failed entry and pushes nothing.
- A cancel writes one failed entry naming the elapsed time, and pushes nothing.
- Every edit, undo, redo, jump, save and close of the busy node is refused, with
  the same sentence in each case; the same operations on another node are
  allowed.
- Each constant's queue and lock match the table in § "Two queues", and what
  `TaskDescription::of_op` gives for each registered op is written out in a test, so
  a new op needs a row. The kind and the lock are checked for the ports no op has too.
- A running quiet task is asked to stop when a task someone asked for is
  queued in its queue; that task waits until the quiet one reports, then
  starts, and the quiet task queued again waits behind it and runs after it.
- Waiting tasks someone asked for are queued ahead of a waiting quiet one, and
  a source's second request replaces its waiting entry, which is told it was
  dropped.
- A waiting quiet task whose node became locked is dropped when it would
  start, its source told so, and the queue is left idle.
- A locking task queued on a node, in the other queue and only waiting there,
  asks a quiet task running on that node to stop; one on another node does
  not.
- A quiet task writes no row, leaves no record in the ring, is not found by
  `running_tasks`, `waiting_tasks`, `task` or the busy notice, locks nothing,
  and is painted as one `quiet` line with no Cancel; once it lands the fast
  queue's line says `Nothing running`.
- The camera model proposal's job, in
  [camera_model_proposal/job/tests.rs](../../crates/sfm-explorer/src/camera_model_proposal/job/tests.rs):
  it runs as a quiet task that nothing reports, writes no row, leaves no
  record and is named on the quiet line as `Camera model proposal` with its
  node and camera; a fast task asked for while it runs cancels it, starts once
  it has stopped, and the job, queued again behind the task, still delivers its
  comparison and its answer; a waiting job that is replaced or dropped is kept
  neither as an answer nor as a failure and is queued again; and queued behind
  a waiting live evaluation, it starts ahead of it.
- The Track Table's table job, in
  [track_table_panel/tests.rs](../../crates/sfm-explorer/src/track_table_panel/tests.rs)
  ([track-table.md](track-table.md) § "Testing"): it runs while a slow task
  holds its node; an edit asks it to stop, and a table it brings back for the
  serial its node has left is dropped; and its kernel stops when its flag is
  set.
- The Track Table's reference picks, in
  [track_table_panel/tests/crop.rs](../../crates/sfm-explorer/src/track_table_panel/tests/crop.rs)
  ([track-table.md](track-table.md) § "Testing"): a task asked for in the fast
  queue asks them to stop, starts once they have, and they are queued again
  behind it; they run while a slow task holds the node; an edit asks them to
  stop and keeps no pick for the version the node left; and their work stops
  when its flag is set.
- Two operations in different queues run at the same time, and the fast one
  lands while the slow one is still running.
- Three operations started in the same queue run one after the other, in the
  order they were started, each starting in the poll that lands the one ahead.
- A locking task makes its node busy from the moment it is queued: an edit, a
  close and a second locking task in either queue are each refused with the
  waiting sentence, then with the running sentence once it starts, and
  accepted again once it lands. The task itself starts and lands.
- A start function's id names its task while it waits: an adjustment queued
  behind another node's task is found by that id, then starts and installs its
  answer.
- Cancelling a waiting task removes it before its job runs, writes its
  *cancelled before it started* row as whoever asked, puts it in the ring with
  no cost, frees its node and leaves the running task alone.
- A waiting task's row and record are timed from when it started, not from
  when it was queued.
- A locking task in the other queue is refused on the busy node with the busy
  sentence and starts on another node, which it then locks.
- The record of finished tasks keeps the last `FINISHED_KEPT`, and a task pushed
  out of it is found by nothing.
- **The value was not copied to run in the background**: the base `Arc` the
  worker was handed is pointer-equal to the one the node is still drawing.

Panel, through `test_support::run_frame_headless`:

- The three states paint what they should: idle with nothing run (`Nothing
  running` under each queue), idle with a finished operation, and running with a
  measured fill and with nothing measured.
- A running line's fill at a fraction of 0.25 and 0.75 covers that fraction of
  the 227 px line within a pixel, in the selection's tint and in grey once the
  task is asked to stop, and is painted before the line's texts, which are all
  still painted with nothing overlapping; the chosen line is outlined in the
  selection's stroke; the line has no fill once the task has landed. The span
  of an unmeasured fill is a band of at most 30 % of the line that moves with
  time, stands at the middle with animations off, and covers the whole line,
  held, once the task is stopping.
- Computed from `Visuals::dark()` and `Visuals::light()`, composited in linear
  light over the panel, the running and the stopping fills are each at least
  1.6 : 1 to the panel, strong text over them at least 7 : 1 and the ordinary
  text colour the line's dim texts are drawn in at least 3 : 1, the leading
  edge at least 2 : 1 to the running fill, and the stopping fill is grey where
  the running fill has the selection's blue.
- While a task has the phase `build SIFT features`, `build SIFT index` or `build cluster patches` open its line
  names the cache and not the operation, the title line names the operation all the
  while, and the line names the operation again in the next phase.
- With a task in each queue, each line shows its own, and the phase list is
  the slow task's until the fast one is chosen, and stays the fast one's once it
  has finished.
- With a task in each queue, at 170 px and 190 px tall, both lines and the
  chosen task's newest stage are painted; the running table's newest stage is
  painted at 190 px. At 200 px a table watched at its tail is still at its tail
  on the first frame after its task lands and after it, and a finished task the
  panel never drew while it ran opens at its first stage.
- With a task running and one waiting in each queue, at 170 px and 190 px,
  each waiting task has its line with its cancel button and the newest stage is
  still painted; with two more waiting in the slow queue there is still one
  waiting line a queue, carrying `+2`, and the newest stage is still painted at
  170 px.
- With a slow task running, a quiet task running and a task waiting in the
  fast queue, at 170 px and 190 px, the quiet line, the waiting line and the
  newest stage are painted, and the quiet line has no Cancel.
- A running task's line in the default panel width cuts a long operation name
  rather than drawing anything over anything else.
- At 227 px a running line and a waiting line each keep the node's whole short
  name (`dino`, `bull`) beside a cut operation name, and a long node name beside
  an operation name that fits is cut out of the middle, with nothing
  overlapping or leaving the panel.
- With a long node name, a count and a status at the default width, the title
  line paints the count, the node's name cut out of the middle and the status,
  with nothing overlapping or leaving the panel, and the whole title on hover.
- A task that finished paints neither `cancelled` nor `failed`; one that was
  cancelled paints `cancelled` on its idle line and its title line, and one that
  failed paints `failed` on both; a task taken out of its queue is recorded as
  cancelled; and at 227 px a cancelled task's idle line holds the word, the
  node and the cost without overlapping, for costs from `<1 ms` to `150.0 s`
  set on its record rather than measured.
- A chosen task that was refused before it reported a stage paints its title
  line, `failed` on it and on its idle line, and its refusal under the title;
  a task cancelled while it waited, once chosen, paints its title line,
  `cancelled` and its *cancelled before it started* sentence.
- Cancel is disabled, with its tooltip, for an operation whose kernels do not
  poll the flag, and live for one that does.
- With a reported `round 4/9` from the solve and `iteration 4/60` from the
  open fifth round, the title line paints `round 5/9 · iteration 4/60` at
  520 px; at 227 px it paints the round and the iteration's numbers at least,
  beside the node, with nothing overlapping, and the whole with the reading
  rule on hover. Between rounds, with nothing open inside the solve, it paints
  `round 4/9`. In the collector a closed round's iteration count goes with it,
  a count is `under_way` exactly while a stage is open inside its own, and with
  no counting stage open there is no count. A Find Nearby Tracks run that
  counted `image 84/84` in its `guided` phase paints that count while the
  phase is open, and no count once `depth layers` has opened beside it
  without one, while the wire's `progress` is still `image 84/84`.
- Once a running task is asked to stop, `stopping…` is painted on its title
  line while it is the chosen task, and on its queue's line too where the word
  fits beside the names, at 260 px both while it is chosen and while another
  task is; the count stays, and Cancel is disabled with the stopping tooltip;
  none of it is painted before the request or after the task lands.
- A stopping Bundle adjust on a long node name keeps at least `Bund…` of the
  operation's name on its line at 227 px and at 180 px, chosen and with
  another task chosen, and at 227 px the node keeps its share rather than give
  it to the word, with nothing overlapping or leaving the panel.
- A status replaces the previous one rather than adding a line, and the panel
  shows nothing there for an operation that has never set one.
- **Every op and every `Operation` that declares `cancellable` really is**: cancelling each
  one stops it, writes the cancelled entry, pushes no version and appends no
  node. A declaration nothing checks is a declaration that rots. Each is
  started over a fixture that can really run it: the open over a saved
  `embedded_patches` file with patch frames and a photograph per image, the
  adjustment and the resection over the resection node, the conversion over a `sift_files` node
  with a `.sift` companion per image, the bench steps including geometry search
  over a node with a point on its bench and a photograph per image, the
  descriptor search over a workspace with `.sift` files and a built `.kdf`.
  What is held to the claim is the kernel rather than a stand-in for it. A
  quiet operation writes no row, so its claim is held on its answer: the live
  evaluation's job, run with the flag already set over the bench fixture,
  answers `Cancelled`, and a proposal's job on a spline camera, with the
  preview and without it, sends nothing.

`crates/sfm-explorer/src/state/open/tests.rs`, the open over real files:

- A file without thumbnails gets every row at once, from a vouched-for `.sift`
  first, the photograph second and the grey placeholder last, held by the node
  while the value carries none, and the `thumbnails` stage says how many came
  from where.
- A file with patch frames and no bitmaps gets the column rendered and marked
  for display, a tile for a point two photographs see and a zero row for one
  seen once, under `patch bitmaps`, `decode photographs` and `render`.
- The value keeps the file's content hash with the display column in it; a
  plain Save writes the file's own columns back with the same hash, and a Save
  that folds an edit mints a version whose hash is the written file's.
- A path that is not a file is refused before anything starts and logs nothing;
  a photograph is refused with what the viewer opens and how to make one, in
  a workspace and outside one, with a path that needs quoting quoted, a
  directory naming the `.sfmr` files it holds or, holding none, how to make
  one; a damaged `.sfmr` lands with the reader's error, a ZIP archive under
  another name opens, and the File menu's refusal of a photograph leaves the
  other files it was given to open;
  an open started while another fast task runs waits and then lands, and one
  started while a slow one runs starts at once; several files open in order as
  one task, a missing one a failed row of its own.
- Save As Minimal writes the minimal file and leaves the node where it was, and
  is refused over the node's own file ([saving.md](saving.md)).

`crates/sfm-explorer/src/mcp/tests.rs`, over a fake operation held open on the
editing fixture's node, so the wire is read at an instant the test chose:

- `get_background_tasks` answers one shape running and finished: the same
  `operation`, `queue`, `reconstruction_label` and `operation_id` either way, a
  cost no shorter than the elapsed it was read at, and `running` telling the two
  apart. A session that has run nothing answers both queues with `running` and
  `last_finished` null and `waiting` empty.
- A task waiting behind another reaches the wire as waiting: its handle, past
  the window measured from when it was queued, carries `waiting: true`;
  `get_background_tasks` lists it under its queue's `waiting` and answers about
  it by id in the waiting shape; `get_scene` lists it after the running task;
  and `cancel_background_tasks` with no argument lists it under `removed`,
  after which its id answers `finished` with the *cancelled before it started*
  row and the deferred reply is that refusal.
- A deferred reply finds its task by id after a task from the other queue has
  landed behind it, which is the case a single slot of the last finished task
  got wrong.
- `cancel_background_tasks` with no argument asks every running task to stop;
  naming one of two stops that one alone; a named task that has finished is
  listed under `refused`. The old tool names are refused as unknown.
- A step that starts nothing answers at once, with the version its node stands
  at, while another node's task runs in the other queue.
- **Its `phases` is the transcript and the entry is the summary of it**: every
  run the wire reported is counted in the row the entry folds it into, and the
  entry is then held to the panel's own rows through the agreement assertion
  every other breakdown test ends on.
- A breakdown longer than `DETAIL_EVENTS` is the dropped line and the last 128
  rows, and reads the same after the operation ends as it did during it.
- **`get_scene`'s `background_tasks` entries do not grow with the solve**: an
  entry's whole key set is asserted, so a field added to the most-polled reply
  on the surface is a deliberate act. The list is empty before an operation and
  again after it.
- A running live evaluation is not in `get_scene`'s `background_tasks` or in
  `get_background_tasks`, and `cancel_background_tasks` with no argument
  finds nothing to stop and leaves it running ([mcp/tests/bench.rs](../../crates/sfm-explorer/src/mcp/tests/bench.rs)),
  and the same holds for a running proposal's job
  ([mcp/tests/edit.rs](../../crates/sfm-explorer/src/mcp/tests/edit.rs)).
- The apply timeout's message names the operation only while one is running, and
  the notice it reads is empty before the operation, set during it, and empty
  again afterwards.

`crates/sfm-explorer/src/layout/tests.rs` and `dock/tests.rs`: the default
layout's left column is a top-bottom split of Scene over Background Tasks at
0.72, and its home position is the left edge with Scene as its group-mate. A
layout file naming the old `background_task` is refused with the unknown-panel
message naming `background_tasks`. The Panels menu's Background Tasks item is
covered with every other panel's ([panel-layout.md](panel-layout.md) §
"Testing").

## Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| left column split (`Layout::default`) | `0.72` | Scene's share of the left column; Background Tasks takes the rest |
| Background Tasks home edge / share | left / `0.18` | Same edge and share as Scene, whose group-mate it is |
| `FINISHED_KEPT` | `16` | How many finished tasks the ring keeps for the deferred reply, Surface Tiling's wait, the panel's idle lines and `get_background_tasks` (§ "Rust API") |
| `REPLY_DIRECTLY_WITHIN` | `200 ms` | How long a tool waits before answering with a handle instead of a result (§ "On the wire") |
| repaint tick while running | `100 ms` | The elapsed counts up between reports, and a worker deep in a silent stage sends none for a frame to ride on |
| seconds shown to | one decimal | The cost column is read here while it moves, and at ten frames a second a hundredths digit only spins ([action-log.md](action-log.md)) |

## Non-goals

- **More than one task per queue at a time.** The slow queue's operations
  saturate the machine, and running the fast queue's one after another is
  simpler to reason about than scheduling several at once.
- **Two locking tasks on one node.** A node has one cursor, and two tasks
  computed from it would make two versions with the same parent.
- **Moving a task between queues.** A task's queue is chosen when it is started.
- **Backgrounding point edits.** They cost microseconds, and a frame of latency
  is a worse deal than the freeze it avoids.
- **Moving GPU uploads off the frame.** They run against the device and the
  queue on the GUI thread, and shortening them is a separate piece of work with
  a different mechanism. What remains of the freeze is whatever the upload
  costs, which is 6 ms for a bundle adjustment and the larger part of an undo
  across one.
- **Editing a node while an operation runs on it.** The operation is a function
  of the value it was handed, and an edit underneath it would produce a version
  whose parent is not the version it was computed from.
- **Persisting a running or waiting operation.** Quitting abandons every one.
- **Progress from a kernel that does not report it.** The panel shows the
  sliding band and the open phase's name, and says nothing it cannot measure.
- **One task per node rather than per queue.** Per node is the natural
  generalisation and would cost little in the state. It is not done because two
  solves at once is a slower way to do one thing, for the reason each queue runs
  one task at a time.
- **A history in the idle panel.** Each queue's line keeps the last task that
  finished from it and no more. What was run and what it cost is the Action
  Log's job, and a second short list of it in the panel would be a second thing
  to keep in step.

## Open questions

- **Competition for the cores.** A fast task beside a bundle adjustment shares
  rayon's global pool with it (§ "Two queues"). How much a Fit slows the
  adjustment, and how much the adjustment slows the Fit, has not been measured
  on `dino_dog_toy-embedded`. If the fast tasks wait too long for the pool, a
  small dedicated rayon pool for the fast queue is the alternative. It costs a
  second set of threads, and a fast task's kernels would have to be installed
  into that pool with `ThreadPool::install`.
- **Long tasks in the fast queue.** Some fast-queue operations are not reliably
  short: Open renders display patch bitmaps by decoding every photograph,
  Geometry search decodes every image that could see its patch, and Find nearby
  tracks and Create track at pixel read every `.sift` file and the cluster
  patches. An open can therefore wait behind one of them for seconds. They have
  not been measured, and whether Open should go ahead of waiting bench steps, or
  the longest of them belong in the slow queue, is not decided.
- **Add image to tracks** is in the slow queue because
  its cost grows with the reconstruction. It takes about a second on
  `seoul_bull_sculpture`. If it is usually that short, the fast queue may
  suit it better.
- **How long an asked-for task waits for a quiet one to stop.** For the live
  evaluation, on the `seoul_bull_sculpture` and `kerry_park` ground truths with
  the photographs in memory, one evaluation takes 1 to 18 ms, and a bench step
  queued while one ran started 25 µs to 3.3 ms later (under 0.2 ms in most of
  24 trials), well inside `REPLY_DIRECTLY_WITHIN`. An evaluation that has to
  decode its photographs from disk polls the flag only on either side of the
  decode, so its wait is up to one decode; that was not measured on a large
  fixture. For the camera model proposal's job, on `dino_dog_toy-embedded`
  (85 images, one `SIMPLE_RADIAL` camera, 20,407 points, 374,911
  observations) proposing `SFMTOOL_PINHOLE`, the switch alone takes about
  150 ms and the job with the preview about 300 ms. A fast task queued before
  the switch began started 0.25 ms later; one queued during the switch waited
  for the rest of it, up to 150 ms; and one queued during the retriangulation
  waited up to 130 ms, because the retriangulation polls only between its three
  stages and its solve stage is most of it. So the wait is up to the rest of
  the stage the job is in, about 150 ms on this fixture. That is less than
  `REPLY_DIRECTLY_WITHIN` on its own, but a tool whose fast task then takes
  more than the remaining 50 ms or so answers with a handle where it would
  otherwise have answered directly. On the `kerry_park`
  ground truth (48 images, 391 points) the whole job takes about 7 ms and no
  wait exceeded 3 ms. Whether the proposal's job should be exempt from
  cancellation once it has started is in
  [edits/switch-camera-model.md](edits/switch-camera-model.md) § "Open
  questions".
- **A bench step on the node a slow task holds** is refused, because the bench
  step pushes a version into the same history. The bench could be given a
  history of its own, but that is a document-model change.
