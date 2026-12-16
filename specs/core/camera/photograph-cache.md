# Photograph Cache

The photograph cache holds decoded photographs as photograph tiles, keyed by
file path, shared across threads and bounded by a byte budget, so that SfM
Explorer's panels and background jobs, and the commands that read a
reconstruction's photographs through the Python `PhotographCache`
(`sfm web-export`, `sfm embed-patches` and `sfm compare --strips` among
them), decode each photograph once rather than once per use. Decoding a
photograph from JPEG and building the image pyramid the patch samplers read
(the photograph plus successively halved copies, down to one or two pixels on
the short side) is the expensive part of every operation that reads pixels,
such as drawing a photograph in the viewer or measuring how well a point's
patch matches in each photograph that sees it. The cache cuts each decoded
pyramid into tiles, keeps the tiles and drops the pyramid, and answers each
photograph as a tiled photograph that reads its tiles through the cache
(`TiledPhotograph`, [view-region-pyramids.md](view-region-pyramids.md)), so
that whichever part of the program asks next, on whichever thread, gets the
same pixels without reading the file again, and so that memory stays under
the budget however many photographs the reconstruction has or a caller asks
for at once. A second
budget, the build budget, bounds the whole decodes in progress on one cache at
once, so a caller asking for hundreds of photographs does not hold hundreds of
decodes in memory together.

## Why it exists

The case that shaped it is *Find matches by geometry* on a 368-image
reconstruction at 3840×2160 (DaeguMuseumMasks, one camera, 65,385 points), run
on a 32-thread, 64 GB machine. Without the cache, the viewer kept only what a
panel had drawn, in a map on the GUI thread; a background step decoded every
other photograph itself, one at a time, and dropped them when it finished. The
search's `decode images` phase took 15.3 s for 362 photographs, and the same
again on a second run, while its `score views` phase took under 2 ms.

With the cache, the geometry search reads only the images that could see the
patch (see "The geometric cull" below), the misses decode in parallel, and what
a run decodes stays for the next. On the same reconstruction the `decode
images` phase takes 0.5 to 1.7 s on the first run and under 2 ms on the second,
with the same images matched. Opening that file with its patch bitmaps dropped,
which reads every photograph to render them, spends 3.95 s in `decode
photographs` the first time and 10.7 ms when the same file is opened again.

A pyramid of a 3840×2160 RGB photograph is 24.9 MB at level 0 and about 33 MB
with its eleven lower levels, and its tiles, each with a one-pixel border, are
about 0.8% more, so all 368 would be 12 GB. That is why the cache has a byte
budget, and why the callers that ask for many photographs first
leave out the ones they will not read.

Photographs of 200 megapixels are why it keeps tiles rather than whole
pyramids. One of 16320×12240 is 571 MiB as RGB and 762 MiB as a pyramid of
its 14 levels, so a Track View of a 17-image track of them asked for 13.6 GB of
pyramids on every frame, and under a smaller budget each decode evicted a
photograph the next frame asked for again. Read as tiles, a kernel holds the
regions its renders read and a panel the tiles it draws, so neither the size
nor the number of the photographs sets what a reader holds; the mipmaps of
[mipmaps.md](mipmaps.md) then let an out-of-core photograph be read a tile at
a time without decoding it whole.

## Rust API

The cache lives in
[photograph_cache.rs](../../../crates/sfmtool-core/src/camera/photograph_cache.rs),
beside `ImageU8Pyramid` in [image.rs](../../../crates/sfmtool-core/src/camera/image.rs),
exported as `sfmtool_core::camera::PhotographCache` together with
`PhotographCacheOptions`, `BuildReservation`, `GetError`, `PeekedPhotograph`,
`GetManyTally`, `MipmapBuildReport` and `PhotographCacheStats`, the layout and tile requests'
`PeekedLayout`, `PeekedTile`, `TileError` and `TryDecode`, and `read_layout`'s
`PhotographLayout`. `default_budget_bytes`,
`default_build_budget_bytes`, `BUDGET_ENV_VAR`, `BUILD_BUDGET_ENV_VAR` and
`SLOT_WAIT_POLL` are
reached through `sfmtool_core::camera::photograph_cache`. It is in `sfmtool-core` rather than
the viewer so that `render_display_patch_bitmaps`, which `sfm web-export` also
calls, can take one.

```rust
/// Decoded photographs as photograph tiles, keyed by path, shared across
/// threads, each answered as a tiled photograph that reads its tiles through
/// the cache. A handle on state shared with the photographs it answers.
pub struct PhotographCache { /* … */ }

/// The settings a cache is made with. `Default` gives `default_budget_bytes()`,
/// `default_build_budget_bytes()` and `PHOTOGRAPH_TILE_SIZE`.
pub struct PhotographCacheOptions {
    pub budget_bytes: u64,       // photograph tiles kept; 0 keeps nothing
    pub build_budget_bytes: u64, // whole decodes in progress on this cache
    pub tile_size: u32,          // the side of the tiles each decode is cut into
}

impl PhotographCache {
    /// A cache keeping up to `options.budget_bytes` of photograph tiles, cut
    /// from pyramids each of `ImageU8Pyramid::full_levels` depth for its
    /// photograph's size, with the whole decodes in progress on it bounded by
    /// `options.build_budget_bytes`. A budget of 0 keeps nothing: every call
    /// decodes and hands back tiles no one else will see.
    pub fn new(options: PhotographCacheOptions) -> Self;
    pub fn budget_bytes(&self) -> u64;

    /// Reserve up to `wanted` whole decodes of `bytes_per_build` estimated
    /// bytes each against the build budget, with one compare-exchange loop
    /// on the cache's count; never waits. Grants as many as fit, and one when
    /// none fit, so a caller always makes progress.
    pub fn reserve_builds(&self, bytes_per_build: u64, wanted: usize) -> BuildReservation<'_>;

    /// One decode, if it fits under the build budget or nothing at all is
    /// reserved: `None` otherwise, so the count passes the budget only by one
    /// decode that runs alone. Never waits.
    pub fn try_reserve_build(&self, bytes: u64) -> Option<BuildReservation<'_>>;

    /// How many builds or whole decodes of the photograph at `path` fit in
    /// the build budget at once, as `reserve_builds` would grant them from
    /// an empty count: at least one, at most the rayon pool's size. Reserves
    /// nothing; what a caller handing `get_many` photographs a group at a
    /// time (the viewer's *Build mipmaps*) sizes its groups by.
    pub fn builds_that_fit(&self, path: &Path) -> usize;

    /// The photograph at `path`, holding its layout and the cache's handle on
    /// its tiles and no pixel, decoding it into tiles only when none of them
    /// is kept. Waits while another thread is decoding the same path, and
    /// then answers from its decode rather than decoding a second time, or
    /// decodes in its place if that thread stops. A decode it makes is
    /// reserved with `reserve_builds`. An out-of-core photograph whose mip
    /// level files are missing or stale has its mipmap made in the slot the
    /// same way, reporting the phases `decode`, `reduce` and `encode` through
    /// `progress` (§ "Making a mipmap"). An error when the file does not
    /// exist, cannot be read, or has a side over `MAX_JPEG_SIDE` (65535), and
    /// `Cancelled` when `progress` is cancelled while it waits, decodes or
    /// builds. Under a budget of 0 the photograph holds every tile of its
    /// decode.
    pub fn get(&self, path: &Path, progress: &Progress<'_>)
        -> Result<Arc<TiledPhotograph>, GetError>;

    /// The photograph at `path` if every tile of it is kept, without reading
    /// or stat'ing anything and without waiting on a decode in flight.
    pub fn peek(&self, path: &Path) -> Option<Arc<TiledPhotograph>>;

    /// `peek`, telling a remembered failure apart from no answer yet.
    pub fn peek_state(&self, path: &Path) -> PeekedPhotograph;

    /// Whether every tile of the photograph at `path` is kept, so `peek`
    /// would answer it: reads, waits on and allocates nothing, and is no use
    /// for the eviction order.
    pub fn keeps_every_tile(&self, path: &Path) -> bool;

    /// Whether a read of `path` would be answered from what the cache holds,
    /// without making a mipmap, decoding the photograph whole or waiting on
    /// another caller doing either: its slot is in the map and not being
    /// made, and reads its mipmap from files on disk or keeps every tile of
    /// its in-core decode. Reads no file, not even the photograph's stamp;
    /// the answer is the slot's state when asked. The Python reads ask it to
    /// choose whether a read runs on a thread of its own.
    pub fn reads_without_waiting(&self, path: &Path) -> bool;

    /// `get` for every path, the misses decoded in parallel on the rayon
    /// pool. One entry per path, in order, and a tally. Counts `images`
    /// through `progress`, in order whichever worker answers, and polls it for cancellation before each path and
    /// as `get` does. The answers hold no tile, so the call holds no pyramid.
    /// It resolves each path's layout first, reading an out-of-core
    /// photograph whose mipmap is current from its files with nothing
    /// reserved, and makes the misses, whole decodes and missing or stale
    /// mipmaps, in groups sized by the build budget, passing on a build's
    /// messages through `progress` but not its phases, and reporting the
    /// value `mipmaps_made` as each build finishes, also in order.
    pub fn get_many(
        &self,
        paths: &[&Path],
        progress: &Progress<'_>,
    ) -> Result<(Vec<Option<Arc<TiledPhotograph>>>, GetManyTally), Cancelled>;

    /// Make the mipmaps of the out-of-core photographs among `paths` whose
    /// files are missing or stale, and report what was done for each path.
    /// Each header is read first, on the rayon pool, so an in-core
    /// photograph is decoded by nothing;
    /// the out-of-core ones go to one `get_many`, whose `Progress` reports
    /// `progress` hears. A path that cannot be read, whose workspace file is
    /// invalid, or whose build fails is in `failed` and does not stop the
    /// others. The photographs `get_many` answers are dropped, so under a
    /// budget of 0 nothing is kept. What `sfm sift --extract` and the
    /// Python `PhotographCache.build_mipmaps` call.
    pub fn build_mipmaps(&self, paths: &[&Path], progress: &Progress<'_>)
        -> Result<MipmapBuildReport, Cancelled>;

    /// The layout and tile requests of § "Layouts and tiles". `layout` and
    /// `peek_tile` read nothing and never wait; `request_layout` reads the
    /// header, and for an out-of-core photograph checks its coarsest mip
    /// level file; `try_decode_tiles` is a panel's decode, which never waits;
    /// `get_tile` decodes when its tile is not kept, and
    /// `view_region_pyramid` and `get_level` read the photograph `get`
    /// answers, each decoding as `get` does, an out-of-core photograph's
    /// tiles from its files (§ "Out-of-core photographs"). None of these
    /// makes a mipmap: an out-of-core photograph whose files are missing or
    /// stale is `Building` to `layout` and `peek_tile`, and all four reads
    /// answer `Changed` for it, decoding nothing, until a `get` or
    /// `get_many` makes its mipmap. The four
    /// that can decode a whole photograph take the caller's `Progress` and
    /// poll it for cancellation as `get` does; `request_layout` takes one for
    /// the hash its check can make of the original.
    pub fn layout(&self, path: &Path) -> PeekedLayout;
    pub fn request_layout(&self, path: &Path, progress: &Progress<'_>) -> Result<(), Cancelled>;
    pub fn peek_tile(&self, path: &Path, key: TileKey) -> PeekedTile;
    pub fn try_decode_tiles(&self, path: &Path, keys: &[TileKey], progress: &Progress<'_>)
        -> Result<TryDecode, TileError>;
    pub fn get_tile(&self, path: &Path, key: TileKey, progress: &Progress<'_>)
        -> Result<Arc<PhotographTile>, TileError>;
    pub fn view_region_pyramid(&self, path: &Path, regions: &LevelRegions,
        progress: &Progress<'_>) -> Result<ImageU8Pyramid, TileError>;
    pub fn get_level(&self, path: &Path, level: usize, progress: &Progress<'_>)
        -> Result<Arc<ImageU8>, TileError>;

    /// The blocking reads of § "Layouts and pixels for a script", behind the
    /// Python `PhotographCache`'s `layout`, `read_level`, `read_tile` and
    /// `read_region`. `read_layout` reads the header and, out of core, the
    /// region answer, making no mipmap; the three reads answer the pixels
    /// every kernel samples, reading the photograph as `get` answers it, so
    /// making a missing or stale mipmap first.
    pub fn read_layout(&self, path: &Path, progress: &Progress<'_>)
        -> Result<PhotographLayout, GetError>;
    pub fn read_level(&self, path: &Path, level: usize, progress: &Progress<'_>)
        -> Result<ImageU8, TileError>;
    pub fn read_tile(&self, path: &Path, key: TileKey, progress: &Progress<'_>)
        -> Result<ImageU8, TileError>;
    pub fn read_region(&self, path: &Path, level: usize, rect: LevelRect,
        progress: &Progress<'_>) -> Result<ImageU8, TileError>;

    /// Put pixels that did not come from this cache's decode in as `path`'s,
    /// cut into tiles as a decode cuts them and kept as unused.
    pub fn insert(&self, path: &Path, image: ImageU8);

    /// Drop one path's entry, tiles and layout, or every entry, tile and
    /// layout, with what the cache noted of their mipmaps' files (§ "When a
    /// file is not current", § "Making a mipmap").
    pub fn forget(&self, path: &Path);
    pub fn clear(&self);

    /// Tiles, file entries and bytes kept, the budget, the hit, miss, decode
    /// and mipmaps-made counters, the build budget and the bytes reserved on
    /// the build count.
    pub fn stats(&self) -> PhotographCacheStats;
}

/// Decodes reserved on one cache's build count, each of the same estimated
/// bytes: `release_one` gives one back as it ends, and dropping it gives back
/// the rest, a panic included.
pub struct BuildReservation<'a> { /* … */ }
impl BuildReservation<'_> {
    pub fn granted(&self) -> usize;
    pub fn release_one(&self);
}

pub enum GetError { NotFound(PathBuf), Unreadable(String), Workspace(WorkspaceConfigError),
                    TooLarge { path: PathBuf, width: u32, height: u32 }, Cancelled }

pub enum PeekedPhotograph { Decoded(Arc<TiledPhotograph>), Unreadable, NotDecoded }

/// The five counts add up to the paths asked for: decoded whole in core,
/// read from the mip level files of a mipmap found current, mipmaps made,
/// reused from the cache or from another caller's work waited on, and
/// unreadable.
pub struct GetManyTally { pub read: usize, pub from_mipmaps: usize, pub mipmaps_made: usize,
                          pub reused: usize, pub unreadable: usize }

/// What `build_mipmaps` did for each path, each in one list, as given and in
/// the order given: mipmaps made (written, or held in memory when their files
/// could not be written), mipmaps current or made by another caller waited
/// on, photographs in core, and paths that failed with why.
pub struct MipmapBuildReport { pub made: Vec<PathBuf>, pub current: Vec<PathBuf>,
                               pub in_core: Vec<PathBuf>, pub failed: Vec<(PathBuf, GetError)> }

pub enum PeekedLayout { Known(Arc<PyramidLayout>), Building { coarsest: Option<Arc<CoarsestLevel>> },
                        Unreadable(GetError), NotKnown }
/// The coarsest level a build publishes as soon as it is encoded: the
/// out-of-core layout, and one tile of level `K` and of each level below it.
pub struct CoarsestLevel { pub layout: Arc<PyramidLayout>, pub tiles: Vec<Arc<PhotographTile>> }
/// The `Progress::value` a build reports once it has published that level.
pub const COARSEST_PUBLISHED: &str = "coarsest_published";
pub enum PeekedTile { Ready(Arc<PhotographTile>), Building, Unreadable, NotReady }
pub enum TileError { Changed { path: PathBuf }, Unreadable { path: PathBuf, why: GetError },
                     OutOfRange { path: PathBuf, why: String }, Cancelled }
pub enum TryDecode { Decoded(Vec<Arc<PhotographTile>>), Busy }
/// `read_layout`'s answer: the layout every read is served under, and `None`
/// in core or out of core whether level 0 is read from the original.
pub struct PhotographLayout { pub layout: Arc<PyramidLayout>, pub region_readable: Option<bool> }

pub struct PhotographCacheStats {
    pub tiles: usize, pub files: usize, pub bytes: u64, pub budget_bytes: u64, pub hits: u64,
    pub misses: u64, pub decodes: u64, pub mipmaps_made: u64, pub build_budget_bytes: u64,
    pub build_reserved_bytes: u64,
}

/// A quarter of physical memory, clamped to 1-16 GiB; 4 GiB when it cannot
/// be read. `BUDGET_ENV_VAR` overrides it.
pub fn default_budget_bytes() -> u64;

/// The same rule as `default_budget_bytes`: a quarter of physical memory,
/// clamped to 1-16 GiB; 4 GiB when it cannot be read.
/// `BUILD_BUDGET_ENV_VAR` overrides it.
pub fn default_build_budget_bytes() -> u64;

/// "SFM_EXPLORER_PHOTOGRAPH_CACHE_MB": a whole number of megabytes (10^6 bytes).
pub const BUDGET_ENV_VAR: &str;

/// "SFM_EXPLORER_BUILD_BUDGET_MB": a whole number of megabytes (10^6 bytes).
pub const BUILD_BUDGET_ENV_VAR: &str;

/// 50 ms: how often a caller waiting on another caller's decode looks at its
/// own `Progress` for cancellation.
pub const SLOT_WAIT_POLL: Duration;
```

Why it is shaped this way:

- **Keyed by path, not by image index.** An image index is a position in one
  version's image set, and an edit that deletes a camera image renumbers
  the image set although no file changed. A path does not change when the image set is
  renumbered, and two reconstructions over the same workspace share their
  decodes. The key is the path as joined from the workspace directory and the
  image name. It is not canonicalized, since two spellings of one file cost a
  second decode but are never wrong.
- **Taking `&self` and held in an `Arc`.** A caller holds
  `Arc<PhotographCache>` and a background job's closure captures a clone, so a
  worker puts what it decodes where the next worker and the panels find it.
- **`get` waits, `peek` does not.** A worker wants the pixels and is prepared
  to wait for them, as long as its own task is not cancelled: `get` takes the
  caller's `Progress` so that a cancelled task stops waiting on a decode
  another caller started, rather than wait out a decode of a second or more.
  A caller with nothing to cancel passes `&Progress::none()`. `get` reports
  nothing through it but a mipmap's build, which is part of the call that
  makes it (§ "Making a mipmap"). The GUI thread must not wait on a decode,
  so it asks whether they are there: a panel asks for the tiles it draws
  with `peek_tile`, and for those not kept starts a decode with
  `try_decode_tiles`, which never waits (§ "Layouts and tiles"). `peek` and
  `peek_state`, which ask the same of a whole photograph, `peek_state`
  telling a remembered failure apart from no answer yet, have no caller
  outside tests.
- **Tiles, not pyramids.** A decode is cut into photograph tiles of
  `tile_size`, each with its one-pixel border, one level at a time, and only
  the tiles are kept: the tiles a request asked for (`try_decode_tiles`'
  keys, `get_tile`'s key) as used and the rest of the decode as unused, an
  unused tile becoming used when a request reads it (`peek_tile`,
  `get_tile`). `peek` and `peek_state` answer a `TiledPhotograph` made of
  every tile of the photograph (`from_tiles`), the `Arc`s the cache keeps,
  and only when every tile is kept, so a caller on the GUI thread never
  decodes through it.
- **`get` and `get_many` answer photographs that hold no pixel.** The
  photograph they answer holds its layout, its channels and the cache's
  handle on its tiles (§ "Reads through the cache"), so a caller that asks
  for hundreds of photographs holds what the cache's budget holds and no
  more, rather than every tile of every photograph while it holds the
  answers. They decode only a photograph none of whose tiles is kept; one
  that keeps some is answered at once and its renders decode it again for a
  tile that is gone. A kernel takes the answer as its source with no
  wrapping of its own.
- **The cache is a handle on state its answers share.** The cache holds its
  slots, counters and build count in an `Arc`, and each photograph `get`
  answers holds another handle on it, so a photograph read after the cache
  that answered it was dropped still reads: it keeps the cache's tiles alive
  until it is dropped, and decodes again what was evicted. `get` and
  `get_many` keep their `&self` signatures, so the viewer's
  `Arc<PhotographCache>`, a binding's cache on its stack and the
  examples' caches call them as before, and a photograph can never find its
  cache gone. The other ways considered were `get` taking `self: &Arc<Self>`,
  which changes every caller's signature and forces the web export and the
  examples to hold the cache in an `Arc`, and a `Weak` handle, which would
  make a read fail once the cache is dropped, a failure no caller could
  prevent.
- **Under a budget of 0 an answer holds its decode's tiles.** A cache that
  keeps nothing cannot answer a later tile read without decoding the whole
  photograph again, so `get` and `get_many` hand back every tile of the
  decode that made the answer, held until the answer is dropped, as
  `TryDecode::Decoded` does for a panel. The viewer with
  `SFM_EXPLORER_PHOTOGRAPH_CACHE_MB=0` then decodes a photograph once per
  answer rather than once per render. An out-of-core photograph's answer
  holds no tile, so under a budget of 0 each tile it reads is decoded from
  its file again.
- **`get_many` returns one entry per path, in order, and opens no phase.** The
  patch kernels index their view slice by image index, and the caller builds
  that slice from the entries; a `None` entry is an unreadable file. The
  caller names the phase (`decode images` in the viewer's bench steps, `decode
  photographs` in the bitmap render, `read photographs` in the
  cluster-patches build) and writes its note from the tally, since
  what the note should say depends on the caller. The tally counts what the
  call did for each path, so a note can say how many photographs a phase
  decoded, read from mip level files or made mipmaps of; when every
  photograph is in core the two mipmap counts are 0, and each note leaves
  them out. The mipmaps made reach the
  caller as each build finishes too, as the `Progress` value `mipmaps_made`,
  rather than as a count, since `get_many` already counts `images` and a
  stage shows its newest count.
- **Each photograph's depth set by its size.** Every entry has
  `ImageU8Pyramid::full_levels(width, height)` levels, down to one or two
  pixels on the short side: 14 for 16320×12240, 12 for 3840×2160, 9 for
  270×480. That is the depth every other builder of a photograph pyramid for
  the patch kernels uses (`sfm cluster-patches` and the Python patch
  bindings), so a kernel reads the same
  levels from a photograph whichever caller handed it over, and a footprint of
  any size finds a level: a kernel clamps its level at the pyramid's top only
  where a view shrinks the photograph to about one pixel. Depth is not a
  parameter, so the key need not hold it and two depths of one photograph never
  both occupy the budget. The levels past the sixth cost under 0.1% of a
  pyramid's bytes.
- **The build count is the cache's, and nothing waits on it.** Every caller
  that shares a cache shares its count, and two caches in one process do not
  coordinate, so how many caches a program makes decides how many such bounds
  it has: SfM Explorer holds one, `sfm web-export` makes one for its run. A
  count that blocked, like a semaphore, would make a rayon worker wait for
  another caller's permit, so `reserve_builds` grants what fits and always at
  least one decode, and `try_reserve_build`, for a caller that can ask again
  later, is refused instead.
- **`insert`** exists for pixels that are not a decode of the file on disk,
  such as a test fixture standing in for a photograph. It cuts the image into
  tiles as a decode does and keeps them as unused. The entry records the
  file's stamp as it is now, so `get` answers with those pixels until the file
  changes, or until every tile is evicted, when it decodes the file; a read
  of a tile evicted before then decodes the file too. Under a budget of 0 it
  keeps nothing and so does nothing, and the next `get` decodes the file.

Example, a background step in the viewer:

```rust
use std::path::{Path, PathBuf};
use std::sync::Arc;

let cache = Arc::clone(&state.photographs);
let paths: Vec<PathBuf> = needed
    .iter()
    .map(|&i| recon.workspace_dir.join(&images[i].name))
    .collect();
let job = move |progress: &Progress<'_>| {
    let phase = progress.phase("decode images");
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let (photographs, tally) = cache.get_many(&refs, &phase)?;
    // … build ProjectedImage views from `photographs` and run the kernel …
};
```

### The geometric cull

A caller that asks for many photographs to run the patch view selection first
drops the views the selection would reject without reading pixels. The
predicate is `view_could_see_patch` in
[view_selection.rs](../../../crates/sfmtool-core/src/patch/view_selection.rs):
the patch faces the camera, its centre is in front of it, and its projected
footprint overlaps the image. `select_patch_views` tests the same predicate
before it samples a candidate, so a view it rejects is never read and a
placeholder in its slot changes nothing. How the footprint test stays
conservative is in
[patch-view-selection.md](../patch/patch-view-selection.md) § "The geometric
cull".

The viewer's geometry search reads the photographs of the track's own images
and of every image that passes the predicate for the track's patch, through
the height field the search renders a measured track through
(`GeometrySearchOptions::render_surface`), so the cull spans the heights the
selection's renders do. The cull
narrows the search less than one might hope, because it has no occlusion test
and in a capture that circles an object most cameras face most points. On the
DaeguMuseumMasks reconstruction it keeps 151 of 368 images for point 30000,
143 for point 1000 and 335 for point 50000, while the searches admit 8, 21 and
38.

## Budget and eviction

The cache counts the bytes of every tile it keeps, its pixels with their
border. It does not count what the allocator holds besides them, such as the
freed pages `mimalloc` keeps for its purge delay before returning them, so
the process holds more than the budget
([python-bindings.md § "The global allocator"](../../python-bindings.md#the-global-allocator)).
When a decode, or `insert`, takes the total over the budget, it drops
tiles until the total is back under: the unused before the used, among each
the least recently asked for first, and among tiles asked for together the
finer levels first. It never drops a tile the request that made the decode
asked for, which for `get`, `get_many` and `insert` is every tile, so the
photograph just decoded stays whole even over the budget until the next
decode, since its caller is about to read it. A render's read through a
photograph `get` answered (§ "Reads through the cache") that decodes it again
keeps the tiles it asked for as used and the rest as unused, and, while the
photograph's tiles of every level, the bytes of the whole decode, are under half
the budget (`READ_SPARING_SHARE`), drops none of the photograph's tiles
either, as a `get` does; over half, it drops tiles as a tile request does. A
bulk kernel takes its points by reference image, so its next renders read the
rest of that decode, which would otherwise go before the used tiles of the
photographs it has finished with and cost a decode for each further tile.
Under a budget of about one photograph or less, keeping one view's decode
whole would push out the few tiles the other views of the same point need,
which decodes several times as often; half is the line between the two.
Measured on `dino_dog_toy` (85 photographs of 2040×1536, about 12.6 MB of
tiles each) under a 50 MB budget, about four photographs, sparing a read's
decode halves the display bitmaps' decodes (259 to 288 against 539 to 556 on
32 threads); on six 128×128 photographs under a budget of one, keeping every
such decode whole made *Refit all points*' renders decode 554 times rather
than 133, and keeping it whole first decodes less at a budget of about two
photographs. A photograph that lost a tile
keeps its layout and the tiles left, which `peek_tile` still answers and a
`get` answers it from, but `peek` no longer answers it, and a read of a tile
it lost decodes it again. The cache drops only its own `Arc`, so a render
holding a tile keeps it alive until the render ends. Eviction is therefore
safe during any read. The cost is that memory can briefly exceed the budget by
what running renders hold.

An out-of-core photograph read from its mip level files (§ "Out-of-core
photographs") adds a second kind of entry: each file its tiles are decoded
from, its bytes and restart index, counted against the same budget and
evicted as a used tile is, by when it was last read. `stats` counts them as
`files` beside the `tiles`, and its `bytes` are both kinds'. The files of a
build that could not write them, held in memory, are such entries too, but
go after every other entry but the coarse tiles, since only a build makes
them again, and a photograph's own eviction spares them while they are under
half the budget, as a read's decode is spared (§ "Making a mipmap"). The
tiles of such a photograph's coarsest stored level `K` and of the levels
below it, which one decode of level `K`'s file makes (one tile at the default
size, about 0.78 MB for a 16320×12240 photograph), go only after every other
entry, so a photograph whose files have been read can be drawn small at once
whatever was read since.

A `get_many` over more photographs than the budget holds evicts its own
earlier photographs' tiles as it goes, and the next call finds only the tail
whole. Its answers hold none of those tiles, so the call holds the budget and
the decodes in progress, not every photograph: over the 85 photographs of
`dino_dog_toy` (2040×1536) under a 50 MB budget, the answers hold 77 MB
after the call where whole photographs held 1,125 MB, and the call peaks
606 MB over its start, the decodes in progress, where it peaked at 1,187 MB.
A kernel that renders photographs whose tiles went decodes them again: on 32
threads, the display bitmaps of that reconstruction under the 50 MB budget
decode 259 to 288 times rather than 85 and take 0.78 to 0.89 s rather than
0.21 s, peaking at 528 to 557 MB of private bytes rather than 1,147 MB, with
the same bitmaps; on one thread they decode 160 times, once in the read phase
and at most once more in the renders for each photograph. The 32 workers are
in as many reference images at once, which a budget of four photographs
cannot hold. On 32 threads, *Refine all normals* over every tenth point of
that reconstruction decodes 559 times in 1.9 s under 600 MB, 1,734 times in
4.5 s under 300 MB and 4,656 times in 10.5 s under 50 MB, and *Refit all
points* 1,704 times in 5.1 s under 600 MB and 41,691 times in 88 s under
100 MB, with the positions and normals of a budget that holds every tile.
After the cull, a geometry search on the test reconstruction reads 143
to 335 photographs, 5 to 11 GB, so the budget has to hold a few hundred
photographs' tiles for a repeated search to reuse them. The first run's cost
is dominated by how fast the misses decode, which is why `get_many` decodes
in parallel.

The default budget is a quarter of physical memory, clamped to between 1 GiB
and 16 GiB, or 4 GiB where physical memory cannot be read (it is read by
`physical_memory_bytes` in
[machine.rs](../../../crates/sfmtool-core/src/machine.rs)). The
environment variable `SFM_EXPLORER_PHOTOGRAPH_CACHE_MB` overrides it with a
whole number of megabytes of 10^6 bytes; `0` gives a cache that keeps nothing,
and a value that does not parse is ignored. On the 64 GB test machine the
default is 16 GiB, the tiles of about 510 photographs at 3840×2160, of
about 33.5 MB each.

## The build budget

A whole decode holds the photograph's pixels and the tiles it cuts from them
while it runs, estimated at 5 bytes per pixel of the photograph: about 41 MB
at 3840×2160 and 1 GB at 200 megapixels. It cuts level 0's tiles, drops
the image, and makes each next level from the tiles of the one before, with
the 2×2 box filter `ImageU8::downsample_2x` applies, bit for bit, so it never
holds the whole pyramid beside its tiles: the cutting peaks at the image and
its level-0 tiles, about 2.0 times the image's bytes, and once it is cut the
tiles alone are about 1.34 times. The decoder's own peak inside `read_rgb` is
higher. Measured in a release build on an 8000×6000 JPEG (144 MB of pixels),
`get` raises the process's peak private bytes by 2.13 times the image's bytes
and keeps 1.34 times, as the decode into a whole pyramid the cache kept
before did (2.13 times, keeping 1.33), the decoder's own buffers included in
both. Each decode reserves that estimate on
the cache's build count before it reads the pixels, and gives it back when it
ends, whatever the cache's budget, 0 included. The count is an atomic in the
cache, checked against `PhotographCacheOptions::build_budget_bytes`, by
default `default_build_budget_bytes()`, worked out as the cache's budget
is: a quarter of physical memory clamped to between 1 GiB and 16 GiB, 16 GiB
on the 64 GB test machine, or 4 GiB where physical memory cannot be read. The
environment variable `SFM_EXPLORER_BUILD_BUDGET_MB` overrides it with a whole
number of megabytes of 10^6 bytes, and a value that does not parse is
ignored. A build budget of 0 lets each caller decode one photograph at a
time, since `reserve_builds` grants one decode when none fits, and
`try_reserve_build` grants a decode that does not fit when nothing at all is
reserved, so panels decode one photograph at a time too. The same rule lets a
decode larger than the whole budget, a photograph over about 214 megapixels at
the 1 GiB minimum, run alone when the count is idle rather than be refused for
ever.

- **`get`** reads the photograph's header once it has marked the slot as
  being made, whether the slot was empty or a maker that stopped has just
  emptied it, and reserves its one decode with `reserve_builds`. It holds
  nothing while it waits on another caller's decode.
- **`get_many`** first resolves each path's layout, in parallel and
  reserving nothing: it answers every path whose slot is made from the file
  as it is now, and every out-of-core photograph whose mipmap it finds
  current (its header and the coarsest mip level file's record, § "Out-of-core
  photographs"), read from its files, since such a read decodes nothing
  whole. Every other path is a miss, an in-core photograph none of whose
  tiles is kept or an out-of-core one whose mipmap is missing or stale, and
  its header gives its size. It then makes the misses in groups, one
  `par_iter` a group, the groups one after another. A group is as many of the
  next misses as `reserve_builds` grants, at most the rayon pool's size and
  at least one, each reserved at its group's largest size. A member that
  finds its slot being decoded or made by another caller keeps its share
  while it waits, since it may take the work over, and gives it back when it
  ends.
- **A maker that stops** (cancelled, failed or unwinding) gives its share
  back before its slot changes state, so the waiter that decodes in its place
  never finds that decode still counted, and reserves for its own decode.
- **A mipmap's build** holds a whole decode, its reduced levels and the
  encoded files, and is reserved as a whole decode is, at the same estimate,
  by the `get` that marks the slot as being made or as one decode of a
  `get_many` group (§ "Making a mipmap").

Since a caller that finds the budget used up is still granted one decode, the
count goes past the budget only by one decode per caller reserving at that
moment: the bound is the build budget plus one whole decode per caller. A
caller that wants several photographs asks for them with one `get_many`, never
with `get` from many workers of one parallel loop.

## Reads through the cache

A photograph `get` or `get_many` answers (with a budget over 0) holds the
path, the slot it was answered from and the layout of the decode that made
it, and reads each tile through the cache
([`CachedTiles`](../../../crates/sfmtool-core/src/camera/photograph_cache.rs)).
A render's read of several tiles, such as the regions of every level a
view-region pyramid copies, asks for them all at once, so it decodes at most
once:

- **The tiles kept.** When the slot still keeps every tile the read asks for,
  the read takes them, marking them used, under the slot's lock and with no
  stat of the file, and is not counted as a hit.
- **A tile evicted.** Otherwise the read stats the file. A file whose length
  or modification time is not the slot's fails the read with
  `PhotographReadError::Changed`, naming it, so a kernel never goes on with
  pixels of two versions of one photograph, which would give results no
  single version gives. The photograph does not pin its tiles or its files'
  bytes for the kernel's run instead, since for hundreds of photographs that
  would be the memory the tiles are there to save. Otherwise the read is a
  `get_tile` of the keys: it decodes the photograph, reserving with
  `reserve_builds`, keeps the tiles asked for as used and the rest as unused,
  and, unlike `get_tile`, drops none of them before the next decode when the
  photograph is under half the budget (§ "Budget and eviction"), or waits on
  the slot while another caller decodes it, polling the render's `Progress`
  as `get` polls the caller's, so a cancelled kernel stops in a
  render that decodes. A decode whose layout is not the recorded one is
  `Changed` too. A file that is gone fails the read with
  `PhotographReadError::NotFound`, a file too large with `TooLarge`, and one
  that cannot be decoded with `Unreadable`, each naming the file.
- **Out of core.** A photograph answered with its out-of-core layout reads
  a tile it does not find kept from the files its slot reads, whatever the
  slot's place in the map, after the same check of the original's length and
  modification time: each mip level file read again after its bytes were
  evicted is compared with the record the slot first read, and a file that
  is missing, holds another record or does not decode fails the read with
  `PhotographReadError::Changed` naming the file, and a slot whose mipmap
  has since been found not current fails it naming the photograph. Such a
  read decodes only the tiles asked for, never the photograph whole.

The errors reach the kernel's caller through the render entry points
([view-region-pyramids.md](view-region-pyramids.md)), as every read error
does: the viewer's operations report them as their failure, and `sfm
web-export` raises them as a `RuntimeError` through `write_web_export`, which
the command reports as its failure. `PhotographReadError` converts from
`TileError` and `GetError` with `From`, keeping the path where the error
has one.

## What an operation's reads cost

A kernel reads photographs thousands of times from inside parallel loops, so
a read opens no phase. A detailed run instead sums what its reads cost and
reports the sums once, when the operation returns
([photograph_read_totals.rs](../../../crates/sfmtool-core/src/camera/photograph_read_totals.rs)):

```rust
// sfmtool_core::camera

/// Run `operation`; where `progress` is detailed and reports, hand it a
/// `Progress` carrying a `PhotographReadTotals`, and report the totals
/// through `progress` when it returns.
pub fn report_photograph_reads<R>(
    progress: &Progress<'_>,
    operation: impl FnOnce(&Progress<'_>) -> R,
) -> R;

/// What one operation's reads of photographs cost: sums every reading
/// thread adds to.
pub struct PhotographReadTotals { /* atomic counts and times */ }
impl PhotographReadTotals {
    pub fn report(&self, progress: &Progress<'_>);
}
```

The totals ride on the `Progress` as its tally
([operation-progress.md](../../gui/operation-progress.md) § "A tally is not a
phase"), so they need no parameter of their own: the cache's reads and the
render entry points already take the caller's `Progress`, find the totals
on it and add to them. They are the totals of the operation whose `Progress`
the reads carry, not of the cache, which several operations may read at once
and whose own lifetime counts `stats` reports. Whoever starts an operation
calls `report_photograph_reads` around it: the Python bindings around every
call ([python-progress.md](../../python-progress.md) § "How a binding takes
it") and the viewer around every background operation, so every kernel that
reads photographs is covered and none calls it for itself. A call inside
another's adds to the enclosing totals and reports nothing of its own.

Without detail the `Progress` carries no totals, and each read's test for
them is one branch on a null reference: no clock is read and nothing is
counted. With detail a read adds to a few atomic counts, as it already adds to
the region pool's, and reads the clock twice.

The report is an `Info` message saying what the times are, then two phases
that have already run, each with a phase inside it for every kind of read
that happened; a kind that did not happen has no row, and an operation that
read no photograph reports nothing. A row's time is the summed time and its
note the counts:

| Row | Note | What it sums |
|---|---|---|
| `photograph reads` | `N reads` | every read the render entry points made ([view-region-pyramids.md](view-region-pyramids.md)), each timed from choosing its path to its last sample |
| › `reused regions` | `N reads` | reads of the view-region pyramid the view kept |
| › `assembled regions` | `N reads, B bytes` | reads that assembled a new view-region pyramid, or copied a `read_source_rect` rectangle; `B` is the bytes assembled |
| › › `assemble` | `N pyramids` | within those, assembling the regions from the photograph's tiles, the cache's time for those tiles included |
| › `tile path` | `N reads` | reads through photograph tiles, the pool having refused their regions |
| `photograph cache` | `N tile reads, M whole decodes` | the four rows below |
| › `kept tiles` | `N reads, T tiles` | tile reads answered from the tiles the cache kept, and the tiles they were answered |
| › `tile misses` | `N reads, T tiles and C coarse levels decoded (A again), B bytes` | tile reads of an out-of-core photograph that found a tile not kept, each timed from finding it missing to keeping what it decoded: the tiles above the coarsest stored level decoded for them, the decodes of a coarsest stored level (each cuts every coarse tile), how many of those two the operation had decoded before, and the pixel bytes of the tiles decoded |
| › › `open files` | `N file entries (A again), B bytes` | file entries opened (a mip level file, or a region-readable original, read from disk, checked and indexed), how many the operation had opened before, and the bytes they hold |
| › › `decode` | `N decodes` | decoding a tile's region, or a coarsest level, from its file entry: the JPEG decode with its colour conversion |
| › › `cut tiles` | `N cuts` | copying decoded pixels into photograph tiles with their borders, and box-filtering the levels below the coarsest stored one |
| › `whole decodes` | `N photographs (A again), B bytes` | photographs decoded whole, by a `get` or `get_many` or by a read of an in-core photograph's evicted tile, each timed from the read of the file to the last tile cut: how many the operation had decoded whole before, and the pixel bytes of their level 0 |
| › › `read and decode` | `N files` | within those, reading the file and decoding it |
| › › `cut tiles` | `N photographs` | within those, cutting the decode into the tiles of every level |
| › `waits on another decode` | `N waits` | waits on the slot while another caller decodes the same in-core photograph whole, or another read decodes a tile of an out-of-core photograph that this read misses (§ "Implementation notes"); a tile read that waited is timed in `kept tiles` or `tile misses` from the end of its wait |

`(A again)` is left out when `A` is 0. A tile, a coarse level, a whole
photograph or a file entry counts as *again* when this operation decoded or
opened the same one earlier; the totals remember each by a hash of the
photograph's path, under a lock taken once for each decode or open and never
for a read the cache answers. Its first copy was then evicted in between, or
never kept: under a budget of 0, or by a slot that left the map. Two of the
operation's threads that miss the same tile, or the same file entry, at once
make it once, the second waiting for the first (§ "Implementation notes").

**The times are wall times summed over threads.** Each is read on whichever
thread made the read, with `std`'s clock, which reads no per-thread CPU time.
With reads running on every worker thread at once, a row's time exceeds the
operation's own by up to the thread count, and a thread the system took off
its core in the middle of a read counts the time it was off. The rows also
nest across the two phases: the time of `photograph cache` is spent inside
reads, so it is part of `photograph reads` too (inside `assemble` and
`tile path`), except for the decodes a `get` or `get_many` makes, which no
render asked for. The counts are exact.

What the rows do not hold: a mipmap's build, which `get` and `get_many`
report under their own phase and the tally `mipmaps_made`
(§ "Making a mipmap"), a wait on another caller's build, and the level of a
mipmap held in memory made again for a read; a miss that makes one counts the
build's time in `tile misses` and no file entry.

## Layouts and tiles

The panels draw photograph tiles (`TileKey`, `PhotographTile` in
[tiled_photograph.rs](../../../crates/sfmtool-core/src/camera/tiled_photograph.rs)).
A kernel reads through the photograph `get` or `get_many` answered, whose
tiles come through `CachedTiles::read` (§ "Reads through the cache");
`get_tile`, `view_region_pyramid` and `get_level` read a tile, a view-region
pyramid or a level whole as such a read does, and have no caller outside
tests. The cache answers each from the tiles it keeps, decoding the photograph when a
tile asked for is not kept, in
[photograph_cache/tiles.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/tiles.rs).
A tile is `tile_size` px a side (512 by default), clipped to its level, with a
one-pixel border of its neighbours' pixels, or the edge pixel repeated at the
level's edge, so tiles drawn side by side with linear filtering show no seam.

- **`layout`** answers `Known` with the photograph's `PyramidLayout` (its
  level sizes and tile grid, of `full_levels` depth; the out-of-core layout
  for an out-of-core photograph read from its files, the in-core one
  otherwise) once the photograph is held or its header has been read and,
  for an out-of-core photograph, its mipmap found current or made;
  `Building` for an out-of-core photograph whose mipmap is missing or stale,
  or being made; `Unreadable` with the `GetError` once a read has failed
  (`GetError::Workspace` when the photograph's workspace file refuses it);
  and
  `NotKnown` otherwise. It reads nothing, waits on nothing and does not stat
  the file. The layout of a photograph the cache has decoded is the one its
  slot keeps, whether or not every tile is still kept, so a panel that asks
  every frame is answered the same `Arc` while the photograph's layout stays
  the same and nothing is allocated; otherwise it is what `request_layout`
  last read, moved to `Known` when a build or a check makes or finds the
  photograph's mipmap current and to `Building` when a read finds a file of
  it not current.
  `Building` carries the coarsest level once a build of the photograph has
  published it (§ "Making a mipmap"), and `None` before.
- **`request_layout`** reads the header and keeps what it says of the
  layout the photograph's tiles are served under, or why it could not be
  read: for an out-of-core photograph it checks the coarsest mip level file
  as the photograph's first request does (§ "Out-of-core photographs"), and
  keeps the out-of-core layout when it is current and `Building` otherwise.
  The out-of-core layout has the levels, level sizes and tile grid of the
  in-core one, differing only in the tier and the number of stored levels,
  so a key valid under one is valid under the other and a panel holding
  either is never answered `OutOfRange` for the difference (a panel's read
  of an evicted level held in memory is answered in core, § "Out-of-core
  photographs"). Layouts are kept whatever the budget, a budget of 0
  included, and are not counted against it, since each is a few dozen
  bytes; `forget` and `clear` drop them. The check can hash the original,
  which runs in the caller's `Progress` as § "Out-of-core photographs"
  says; cancelled then, it answers `Cancelled` and keeps nothing for the
  path, neither a layout nor its slot's answer.
- **`peek_tile`** answers a tile the cache keeps, without reading a file
  or waiting, and counts as a use for the eviction order, marking the tile
  as used, but not as a hit. It answers `NotReady` while the photograph is
  not decoded or the tile is not kept, `Building` for any tile of a
  photograph whose slot finds its mipmap not current, and `Unreadable` for a
  remembered failure or a tile the photograph does not have.
- **`try_decode_tiles`** is a panel's decode. It answers the tiles asked
  for at once, as a hit, when the cache keeps every one of them. Otherwise it
  reads the header, refuses a key the photograph does not have as
  `TileError::OutOfRange` before it reserves anything, and reserves the
  decode with `try_reserve_build`; then it claims the slot only when no other
  caller is decoding in it, giving the reservation back if one is, and
  decodes in the slot as `get` does, keeping the tiles asked for as used and
  the rest as unused. It answers `Busy`, decoding nothing,
  when the reservation is refused or another caller holds the slot, so it
  never waits on a slot or on the build count, and panel decodes take the
  count past the build budget only by one decode that runs alone. The tiles it answers are the caller's
  under a budget of 0, where the cache keeps nothing. A file whose header
  cannot be read is remembered as its failure, as `get` remembers it. An
  out-of-core photograph whose mipmap is current is read from its files,
  which needs no reservation. It never makes a mipmap and never reads an
  out-of-core photograph whole in core: one whose files are missing or
  stale, being made, or turn out missing, not current or changed since the
  slot read them, is `TileError::Changed`, decoding nothing, and `Building`
  from then on, until a `get` or `get_many` makes its mipmap. Under a budget
  of 0 each call decides so from the files as they are. Two cases are
  decoded whole in core and kept by no slot: a level of a mipmap held in
  memory that the slot no longer keeps, and, under a budget of 0, a
  photograph whose last build could not write its files (§ "Out-of-core
  photographs").
- **`get_tile`, `view_region_pyramid` and `get_level`** read as a kernel's
  reads do, though only tests call them. `get_tile` answers a tile the cache keeps, marking it used, and
  otherwise decodes as `get` does, reserving with `reserve_builds` and
  waiting while another caller decodes the photograph, and keeps the tile as
  used; `view_region_pyramid` and `get_level` read the photograph as `get`
  answers it, but none of the three makes a mipmap. An out-of-core
  photograph's tile is read from its files, and a file found missing, not
  current or changed since the slot read it is `TileError::Changed`, naming
  the file, without waiting; an out-of-core photograph whose files were
  already found missing or stale is `TileError::Changed` naming the
  photograph, decoding nothing, until `get` makes its mipmap.
  A level, tile or rectangle the photograph does not have, or an empty
  set of regions, is `TileError::OutOfRange`; a photograph that cannot be
  read is `TileError::Unreadable`, with the `GetError`, whose message names
  the file.
- **`coarsest_level`**, crate-private, is what a display thumbnail of an
  out-of-core photograph is made from
  ([thumbnail.rs](../../../crates/sfmtool-core/src/reconstruction/thumbnail.rs)
  `photograph_thumbnail_row`): level `K` whole, read from the coarsest mip
  level file as `get_level` reads a level, decoding nothing else. It
  answers `None`, reading no more than the workspace file and the header,
  for a photograph its caller decodes itself: one outside every workspace
  (no header is read then), in core, or whose header cannot be read or is
  refused. Asked to make, it makes a missing or stale mipmap first as a
  `get_many` member makes it, passing on only the build's messages; otherwise
  such a photograph is `TileError::Changed`, as `get_level` answers it.
- **Cancellation.** A whole decode can take over a second, so the four
  calls that can make one, `try_decode_tiles`, `get_tile`,
  `view_region_pyramid` and `get_level`, take the caller's `&Progress`,
  which they poll for cancellation as `get` does and report nothing
  through. A cancelled call answers `TileError::Cancelled`, which is never
  remembered: the slot is left as it was, the decode's reservation is given
  back, and the next call decodes. A panel's task passes its own `Progress`,
  or `&Progress::none()`.

## Layouts and pixels for a script

A script, or a command that reads one photograph's pixels outside any
kernel, asks the cache in
[photograph_cache/pixels.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/pixels.rs),
through the Python `PhotographCache` ([python-bindings.md](../../python-bindings.md)
§ `photographs`). Each call blocks, and reads what a kernel reads, so a
script compares its pixels with what the viewer and the kernels sample.

- **`read_layout`** answers the layout `get` answers the photograph under,
  and `PhotographLayout::region_readable`: `None` in core, and out of core
  whether level 0 is read from the original or from its `-mip0`. It reads the
  header and the workspace's `mipmap_options`, and for an out-of-core
  photograph checks the coarsest mip level file as `request_layout` does,
  answering from its record when it is current and otherwise from the region
  test of the original, read whole as a build reads it, so a build made
  next records the same answer. That read and test run as the phase
  `read original` of the caller's `Progress`, since for a large original
  they can take longer than a second, and the call answers
  `GetError::Cancelled` when the `Progress` is cancelled before it reads the
  header, while the mipmap check hashes the original, once the mipmap is
  checked, or once the original is read. It makes
  no mipmap, decodes no pixel and is kept by no slot: the blocking form of
  `layout` and `request_layout`. Its other errors are the `GetError`s a `get`
  answers from the header.
- **`read_level`, `read_tile` and `read_region`** answer level `level`
  whole, the core of the photograph tile `key` without its border, and the
  rectangle `rect` of a level, as one `ImageU8`. Each reads the photograph
  as `get` answers it, so an out-of-core photograph whose mipmap is missing
  or stale has it made first, in its slot, reported through `progress` as
  the value `mipmaps_made` (1); then it copies the rectangle from the tiles
  it covers, reading only those. So the pixels are the ones every kernel
  samples: in core the exact levels of the decode, out of core level 0 from
  the original or `-mip0`, levels 1 to `K` from the mip level files, and the
  levels past `K` box-filtered from level `K`. A level, tile or rectangle the
  photograph does not have, or an empty rectangle, is `TileError::OutOfRange`
  naming the photograph; a photograph `get` could not answer is
  `TileError::Unreadable` with its `GetError`; a file found changed during
  the read is `TileError::Changed` naming it; and a cancelled `progress` is
  `TileError::Cancelled`.

## A changed file and remembered failures

Before decoding, the cache reads the photograph's size from its header and
refuses one with a side of 65536 px or more as `GetError::TooLarge`, naming
the path and the size, without decoding it, in every workspace and with no
workspace. No JPEG frame could hold such a photograph's full-resolution
[mip level](mipmaps.md#which-photographs-are-out-of-core), and one rule for
every photograph keeps its readability the same whatever its workspace sets.

An entry records the file's length and modification time when it is made.
`get` and `get_many` stat the file and decode again when either differs. A file
that cannot be read or is refused is remembered as its error, which costs
nothing against the budget, so a missing file is not reopened on every frame; because the failure
also carries the stamp (or the absence of one), `get` retries it once the file
appears or changes. `peek` and `peek_state` do not stat, since they run every
frame, so they report a remembered failure until the next `get` notices the
file has changed. `forget` and `clear` are the other ways to retry.

**The workspace setting.** A photograph is read under its workspace's
`mipmap_options` ([mipmaps.md § "The workspace setting"](mipmaps.md#the-workspace-setting)),
the qualities its mip level files are named and made at. When the cache makes a photograph's
entry, it finds the photograph's workspace root as `find_workspace_for_path`
does and reads that root's object with `read_mipmap_options`, once per root:
it keeps what it read beside the workspace file's length and modification
time, and reads the file again only when one of them changes, so a session
reads one small file per workspace however many photographs it reads. An entry
records the setting it was made under, and `get`, `get_many` and the tile
requests make it again, as they do for a changed photograph, when the root's
object is not the same any more; a workspace file rewritten with the same
object changes nothing. While the workspace file cannot be read or parsed, or
its `mipmap_options` is invalid, every photograph of that workspace is refused
with `GetError::Workspace`, which names the file and the key, before any
decode, and is remembered as a failure is until the workspace file changes;
`request_layout` keeps it as the layout's failure, the tile requests answer
it as `TileError::Unreadable`, and a read through a photograph the cache
answered as `PhotographReadError::Unreadable` naming the photograph. A
photograph outside every workspace has no setting, and is in core.

## Out-of-core photographs

A photograph in a workspace whose width or height is over 1536 px, and
neither 1 px, is out of core
([mipmaps.md § "Which photographs are out of core"](mipmaps.md#which-photographs-are-out-of-core)),
and when its mipmap is current the cache reads it from its mip level files,
a tile at a time, and never decodes it whole. The code is in
[photograph_cache/files.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/files.rs).

**Whether its mipmap is current.** The first request that needs such a
photograph (`get`, `get_many`, a tile request or `request_layout`) decides
how its slot reads it. It reads the header and the coarsest mip level file,
level `K`, and checks it as
[mipmaps.md § "When a mip level file is current"](mipmaps.md#when-a-mip-level-file-is-current)
says, against the original's facts in a `MipmapSource` the cache keeps for
each spelling of the original's path for its life, read again when the
original's length or modification time change, so the original is hashed at
most once while it stays the same. That hash reads the whole original, so it
runs as the phase `hash original` of the request's `Progress`, checked for
cancellation between the chunks it reads; a request cancelled there answers
`Cancelled`, and the `MipmapSource` keeps no hash and the slot no answer, so
the next request checks the file again. A current coarsest file makes the
photograph's layout the out-of-core one and its region answer the one that
file records; the slot keeps the answer, so a session's start costs one small
file per out-of-core photograph. A photograph whose coarsest file is missing
or stale has its mipmap made by the next `get` or `get_many` (§ "Making a
mipmap"). Under a budget of 0, where no slot is kept, each
request decides so from the files as they are.

**Where its tiles come from.**

| Level | Read from |
|-------|-----------|
| 1 to `K - 1` | the level's mip level file: each tile with its border by `MipLevelFile::decode_region` |
| `K` and below | one decode of the whole of level `K`'s file by `MipLevelFile::decode_region`, on the calling thread ([mipmaps.md § "Strips no wider than 128 px"](mipmaps.md#a-region-of-a-region-readable-original)), each level below box-filtered from the one above as `ImageU8::downsample_2x` makes it, and every tile of them cut and kept together |
| 0 | the original, by `OriginalRegions::decode_region`, when the coarsest record says it is region-readable, indexed when its first level-0 tile is asked for; the `-mip0` otherwise |

A tile decode reads only the restart intervals that hold the tile and its
border, so the bytes a read holds are the file's entry and the tiles it
asked for. Each finer file is checked when the slot first opens it, as
current for the original with the coarsest file's number of stored levels and
region answer, and its record is kept for the slot's life; the original is
read when it is the file the slot was made from. A file read again after its
bytes were evicted is compared with the record first read.

**When a file is not current.** A file that is missing, not current, holds
another record than the one first read or does not decode, or an original
whose index fails, means the mipmap is not current. The request that finds
it marks the slot's mipmap not current, dropping the slot's tiles and file
entries from the files, and `layout` answers `Building`. The readers then
answer in three ways, and none reads the files of two versions or reads the
photograph in core:

- **A kernel's read** (a read through a photograph `get` answered), and
  `get_tile`, `view_region_pyramid` and `get_level`, fail with
  `TileError::Changed` or `PhotographReadError::Changed` naming the file, so
  a kernel never goes on with levels of two versions. Its other reads of
  that photograph, and every kernel read of an out-of-core photograph whose
  files were missing or stale when its slot first checked them, fail with
  `Changed` naming the photograph, decoding nothing, until a `get` makes
  the mipmap. These reads never make one.
- **`get` and `get_many`** make the mipmap in the slot (§ "Making a
  mipmap") and answer the photograph read from its files.
- **A panel's decode** (`try_decode_tiles`) never makes a mipmap: it
  answers `Changed` too, decoding nothing, and the photograph stays
  `Building` until a `get` or `get_many` makes its mipmap, which in the
  viewer is the quiet task *Build mipmaps* the panel queues it for
  ([gui/background-tasks.md](../../gui/background-tasks.md) § "Quiet
  tasks"). The tiles a panel already holds from the files stay drawn until
  it asks for them again.

A file a read found not current is noted with the original's length and
modification time, since the check of the coarsest file alone does not see
it: while the original is unchanged and no build has made the mipmap since,
the check answers the mipmap not current, so the next `get` or `get_many`
builds it, rewriting each level whose file is not current, rather than take
the coarsest file's word and read the same file again. A build mends a
file that is missing or whose record is not current by writing it, so the
same file found missing again, or rewritten (a mipmap directory deleted
twice, another process making the file again), is a first find once more.
When a read finds the same file not current again after that build, under
the same original and still there with the length and modification time it
had when first found, the build left it as it was because its record is
current, though its data does not decode, and no build mends it: the
photograph is then remembered as unreadable, naming the file, until its
original changes or `forget` or `clear` drops it, so neither a panel nor
*Build mipmaps* asks for its mipmap again and again. `forget` and `clear`
also drop the note of a build whose files could not be written.

`get` and `get_many` answer an out-of-core photograph whose mipmap is current
from its slot, with nothing decoded and nothing reserved on the build count:
`get_many` resolves each path's layout before it sizes its groups (§ "The
build budget"), and counts such a photograph as `from_mipmaps` in its tally
when it checked the files itself, or as `reused` when the slot already read
from them.

### Making a mipmap

A `get` or `get_many` that finds an out-of-core photograph's mip level files
missing or stale makes its mipmap in the photograph's slot, as it decodes an
in-core photograph there, with no builder object or queue; the code is in
[photograph_cache/build.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/build.rs).

- **In the slot, on the caller's thread.** The caller marks the slot as being
  made, reserves the build on the build count as a whole decode (§ "The build
  budget"), and calls `build_mipmaps`
  ([mipmaps.md § "How a mipmap is made"](mipmaps.md#how-a-mipmap-is-made)),
  which uses no rayon, for the reason § "Implementation notes" gives for a
  decode. It first checks the coarsest file again, since another process or
  an earlier build may have made the files current since the slot found them
  stale, and then reads them without a build. Every other caller asking for
  the path waits on the slot, polling its own `Progress`, and reads what the
  maker made. `get_many` makes its misses in parallel across photographs, one
  build in each member that answers such a path, in groups sized by the
  build budget, so no more builds are in progress on the cache than the
  budget holds (§ "The build budget").
- **Reading what it made.** The slot then reads the photograph from the files
  the build returned, kept as its file entries with their records, so a file
  read again after its bytes are evicted is compared with the record the
  build wrote, and `layout` answers `Known`.
  A build whose files could not be written (a blocked mipmap directory, a
  full disk) is read from the files it made in memory, level 0 of a
  region-readable original from the original, and a warning through the
  caller's `Progress` says why, once for each photograph, as *The mipmap of
  … is held in memory, since its files could not be written: …*. A slot in
  the map keeps those files as file entries, counted against the budget and
  evicted as other entries are, after every entry but the coarse tiles,
  since only a build makes them again; its own eviction spares them while
  they are under half the budget, as a read's decode is spared (§ "Budget
  and eviction"). A kernel's read of a level evicted since makes the build
  again in memory in the slot, as a build is made and reserved, waiting
  while another caller makes it; the build is deterministic, so each
  level's record is the one first read (one that is not fails the read
  with `Changed`), and it keeps every level it made, so while they are
  under half the budget one build serves the rest of the read; its own
  eviction spares the level asked for whatever its size. So the bytes kept
  pass the budget by at most one photograph's levels, and a kernel reading
  such a photograph a tile at a time makes it again only when other
  photographs have needed the room, or when its levels are over half the
  budget, as a read's decode in core is then made again for a tile it
  lost. A
  slot outside the map (a budget of 0, or one forgotten while a photograph
  reads through it) holds the levels it was made with, as an answer under a
  budget of 0 holds its decode, and makes them again at most once after it
  leaves the map. A panel's decode never makes them again: for a level no
  longer kept it decodes the tiles asked for whole in core, kept by no
  slot, and the slot goes on reading its mipmap. Under a budget of 0 no
  slot is kept, so a panel would never find the levels held: the cache
  notes each photograph whose last build could not write its files, with
  the original's length and modification time, and while the original is
  unchanged `request_layout` answers its in-core layout and a panel's
  decode decodes the tiles asked for whole in core, kept by no slot, rather
  than answer `Building` and have the build made again on every request. A
  build that writes its files drops the note. A build that fails
  otherwise is `GetError::Unreadable` naming the photograph, remembered as
  a failed decode is until the file changes.
- **The coarsest level first.** `build_mipmaps` tells its caller each level
  as it encodes it, the coarsest first, about one decode's time after the
  build starts and before any file is written. The build cuts that level
  into a `CoarsestLevel`, the tiles of level `K` and of each level below it
  as a finished mipmap's coarse tiles are cut, and publishes it: in the
  slot, where `layout` answers it as `Building { coarsest }` until the slot
  reads the files the build made, and under a budget of 0, which keeps no
  slot, in the layout `request_layout` kept for the path when a panel asked
  for one, which is how it reaches the panel that asked. It then reports the
  value `COARSEST_PUBLISHED` through the caller's `Progress`, once a build,
  a `get_many` member passing it on as it passes on messages, so a caller
  that draws repaints as the level lands. A failed build's level is
  dropped; a cancelled build's stays until the next build publishes its
  own, since the photograph is queued again. The level is not counted
  against the budget: it is held only while a build of the photograph is
  unfinished, level `K`'s long side at most a tile, so up to about 1 MB
  each with the cache's 512 px tiles. A build made again in memory
  for a kernel's read publishes nothing.
- **Progress.** A `get` reports the build's phases `decode`, `reduce` and
  `encode`, counting levels, through its `Progress`; a `get_many` member
  passes on only the build's messages, since the phases of members running in
  parallel would overwrite one another, and the call counts photographs as it
  does for decodes, reports the value `mipmaps_made`, the builds it has
  finished so far, as each one finishes, and counts them in its tally's
  `mipmaps_made`; a photograph whose build another caller made while this
  call waited is `reused`. `PhotographCacheStats::mipmaps_made` counts the
  builds that finished, written or held in memory; a build started is a
  miss, and not a decode.
- **Cancellation.** The build polls the caller's `Progress` between its
  stages: after the decode, after each reduced level, and before each level's
  encode and the coarsest file's write. A cancelled maker stops within one
  stage, gives its share back and leaves the slot as it found it, waking its
  waiters; the first to take the slot's lock makes the mipmap in its place.
  The files the cancelled maker wrote are complete, and its successor's
  build reads each file that is current rather than make it again, so it
  makes only the levels not written. The coarsest file is written last, so
  a build that stops never leaves a current coarsest file beside missing
  finer ones, which the check of the coarsest file alone would take for a
  current mipmap.
- **Never from a panel or a kernel's tile read.** `try_decode_tiles`,
  `get_tile`, `view_region_pyramid` and `get_level` never make a mipmap
  (§ "When a file is not current" above), so a panel's task never waits on a
  build, and a kernel's render never starts one.

## In the viewer

SfM Explorer holds one cache, `AppState::photographs` in
[state.rs](../../../crates/sfm-explorer/src/state.rs), made with
`PhotographCacheOptions::default()`. Every reader of the
reconstruction's photographs goes through it except the ones under
"Non-goals":

- **Background steps** (the bench's fits, stage changes, evaluations and
  searches, *Create Track Here*, *Find Nearby Tracks*, *Add image to tracks*,
  and the whole-reconstruction edits *Refine All Normals*, *Refit All
  Points*, *Convert to Patch Surfaces* and *Fill Surface Gaps* in
  [state/edits/](../../../crates/sfm-explorer/src/state/edits/))
  build a `ViewSources` on the GUI thread, which holds per image the path to
  read or nothing, and a clone of the cache. The worker calls `get_many` inside
  the `decode images` phase, whose note gives how many were read from disk and
  how many reused, how many were read from mip level files and how many
  mipmaps made when either is not 0, and how full the cache is afterwards
  ([edits.rs](../../../crates/sfm-explorer/src/state/edits.rs);
  [bench.md](../../gui/bench.md), [background-tasks.md](../../gui/background-tasks.md)).
- **Opening a file** with patch frames and no bitmaps renders them through
  `render_display_patch_bitmaps`, which reads every photograph with `get_many`,
  so the panels and later steps find them decoded
  ([open.rs](../../../crates/sfm-explorer/src/state/open.rs)). `sfm web-export`
  calls the same function with a cache of the default budget it makes for
  its run.
- **Each of these renders** reads its photographs' tiles through the cache
  (§ "Reads through the cache"), so a photograph whose tiles were evicted
  while the operation ran is decoded again, and one whose file is gone or
  changed by then fails the operation with that read's error, naming the
  file: the open, the conversion to embedded patches, which then pushes no
  version, and the bench's steps each report it as their failure, as they
  report the read errors before it.
- **The cluster-patches build**, the second half of *Build Index Files*,
  reads every photograph with `get_many` in its `read photographs` phase, on
  a clone of the cache its job carries, and fails naming the first
  photograph the cache could not hand back, the error that `get` then
  answers from the remembered failure
  ([cluster_patches.rs](../../../crates/sfm-explorer/src/cluster_patches.rs);
  [index-files.md](../../gui/index-files.md)).
- **The Track Table's reference picks**, a quiet task that picks the
  reference observation of each visible point that stores none, read the
  photographs of the point's track with `get`, one at a time on the task's
  thread, on a clone of the cache the task carries, and leave out a
  photograph that cannot be read
  ([picks.rs](../../../crates/sfm-explorer/src/track_table_panel/picks.rs);
  [track-table.md](../../gui/track-table.md) § "The reference photograph").
- **Image Detail** never reads or decodes on the GUI thread, at any budget.
  It calls `display_layout` and `display_tiles` in
  [photograph_requests.rs](../../../crates/sfm-explorer/src/state/photograph_requests.rs),
  which call `layout` and `peek_tile`; while the layout is `NotKnown` the
  first starts one `request_layout` of that path on the rayon pool, and for
  the tiles the cache does not hold the second starts one `try_decode_tiles`
  of them, each recorded in `PhotographRequests` so later frames and other
  panels do not start a second while it runs, and each asking egui for a
  repaint when it ends (50 ms later when the decode answered `Busy`, so the
  panel asks again then). The tiles a decode answers are kept in
  `PhotographRequests` until the panel asks for them, which is how a cache of
  budget 0, which keeps nothing, hands them over; each ask of Image Detail's
  for a photograph drops its kept tiles the ask does not name, a
  photograph's kept tiles are at most 32, or one decode's answer when that
  is more, an answer that would take them past 32 replacing them, and only
  the four photographs answered last are kept.
  A decode's failure is kept there too, apart from the answered tiles and
  for every photograph, with the file's length and modification time, so
  under a budget of 0 the panel says "Failed to load image" rather than
  decode again, until a check of the file on the rayon pool, started by a
  frame that asks for it, finds that the file changed; only then does the
  check ask for a repaint. The failures are not bounded as the answers are,
  since a failure dropped to make room would be decoded again by the next
  frame that shows the photograph, and panels showing more such photographs
  than the bound would decode them in turn and repaint without end. A
  `TileError::Changed` is not kept as a failure: the cache answers the
  photograph `Building` from then on, so the next frame asks for none of
  its tiles and queues it, as below. A key
  the photograph does not have, which
  only a layout read before the file changed size names, makes the decode
  `forget` the path, so the next frame reads the header again. While
  animation plays the panel asks for the next image's tiles a frame ahead
  with `prefetch_tiles`, which starts the same decode and peeks at nothing
  ([multi-panel-image-browser.md](../../gui/multi-panel-image-browser.md)
  § "Image Detail").
- **The 3D view's camera-view background** never reads or decodes on the GUI
  thread either, at any budget, and asks only when the level it wants is not
  the one its texture holds. It calls `display_layout`, and then
  `display_level` for the coarsest level that covers the viewport within the
  GPU's texture limit. `display_level` starts one task on the rayon pool,
  recorded in `PhotographRequests` with the tile decodes, so one task at most
  runs for a photograph whichever panel started it. The task asks for the
  level's tiles with `try_decode_tiles`, answering `Busy` as Image Detail's
  decode does and asked again 50 ms later, and builds the level from the
  tiles `try_decode_tiles` answered, at every budget. It makes no other call
  to the cache, and never calls `get_level`, so no task of the background
  waits on a slot or on the build count. The
  level is kept in `PhotographRequests` after the background takes it, with
  the last levels asked for, three at most and one per photograph, the one
  asked for longest ago dropped first, so a camera-view step back to an
  image just shown finds its level at once; a failure, or a photograph found
  changed, drops the photograph's level. A failure is kept and a key or level
  the photograph does not have handled as for Image Detail's decodes.
  `prefetch_level` starts the same level read for the images before and
  after the one camera view shows, unless the level is kept or a read of the
  photograph runs; it starts a header read where the layout is not known,
  and asks nothing of a photograph that failed or whose mipmap is being made
  ([camera-views.md](../../gui/camera-views.md) § "A step waits for its
  photograph"). The background keeps
  the level sizes, so a resize chooses the level again without asking the
  cache ([camera-views.md](../../gui/camera-views.md) § "Photograph
  background").
- **Track View's pictures**, its patch tiles, crops and their hover views,
  **the Track Table's crops** and their hover views, and **Measurement
  View's endpoint crops** and their hover views, never read or decode on the
  GUI thread either, at any budget, and no panel reads a whole pyramid. Each is
  rendered through `read_peeked` in the same file, which calls
  `display_layout` and then asks for the photograph tiles the render needs
  with `display_tile_set`: every one of them handed over together, from
  the answers kept in `PhotographRequests` or `peek_tile`, or none, while
  one `try_decode_tiles` of the missing ones runs as Image Detail's does.
  It drops no kept tile it does not ask for, since several of the panel's
  pictures read one photograph. Once all are there the render runs on the
  GUI thread on `TiledPhotograph::from_tiles` of exactly those tiles, which
  holds them for the render, so a tile the cache evicts after the peek is
  still read and the render never decodes; a render that needs tiles the
  photograph does not hold is refused with
  `PhotographReadError::NeedsTiles`, which names them, so the tiles a
  picture needs are learned from a render on the coarsest level's first
  tile, which gives the photograph's channels, and asked for together
  ([view-region-pyramids.md](view-region-pyramids.md),
  [track-view.md](../../gui/track-view.md)). While the Track Table's rows
  scroll its crops read through `read_peeked_without_asking`, which runs the
  same render on what the cache and the kept answers already hold and starts
  no read ([track-table.md](../../gui/track-table.md) § "Requests wait for
  the scroll to stop"). Measurement View cuts an endpoint's crop and its
  hover view in one render, so the tiles both need are asked for together
  ([measurement-view.md](../../gui/measurement-view.md)).
- **An out-of-core photograph whose mipmap is not current** is `Building`
  to `layout`, and `display_layout` answers it so to every one of these
  panels, which ask for none of its tiles meanwhile. Each frame that asks
  adds the path to the front of *Build mipmaps*' list in
  `PhotographRequests`, once while it is there (a path the open of its
  reconstruction put further back moves to the front), and the
  viewer's quiet task
  *Build mipmaps* ([build_mipmaps.rs](../../../crates/sfm-explorer/src/state/build_mipmaps.rs))
  makes it with `get_many`, a chunk sized by `builds_that_fit` a run
  ([gui/background-tasks.md](../../gui/background-tasks.md) § "Quiet
  tasks"). A photograph the task could not make is kept as a failed decode
  is, with the file's stamp, so a cache of budget 0, which remembers no
  failure, is not asked to make it on every frame. Image Detail draws a
  spinner with *Building mipmap…* meanwhile, over the coarsest level once
  the build has published it; the background draws that level, keeping
  the previous image's photograph on its own mesh until it lands, as while
  a level loads; and a render through `read_peeked` or
  `read_peeked_without_asking` is `PeekedRead::Building`, whose picture
  (Track View's tiles and crops, the Track Table's crops, Measurement
  View's endpoint crops) draws a spinner with *Building mipmap…* in its
  cell, painted by `patch_pictures::paint_building_mipmap`, the label under
  the spinner where the cell has room for it and on the cell's hover. Only
  a read that asks queues the photograph, so the Track Table's rows queue
  nothing while they scroll. A spinner asks for the frames it turns in, so
  a panel repaints every frame only while it draws one, and the run of
  *Build mipmaps* wakes the viewer as each build of its chunk publishes
  its coarsest level, once a build, and again as it ends.
  No panel's task makes a mipmap or waits on one.
- **A photograph its workspace file refuses** (the file cannot be read or
  parsed, or its `mipmap_options` is invalid) is
  `DisplayLayout::WorkspaceFileError` with the file's error, from the
  layout's `GetError::Workspace` or from a decode's `TileError::Unreadable`
  with one, and from a build of *Build mipmaps* that failed because the file
  broke after the photograph was queued, which the task finds by reading the
  header again, since `get_many` answers no error for a path and a cache of
  budget 0 keeps none. `PhotographRequests` keeps it as a failure, as it
  keeps a failed decode, but with the workspace file's stamp in place of the
  photograph's, taken before a second read of the header that finds the
  refusal still there, so a file fixed while the first read ran is not kept
  with the fixed file's stamp: a look starts a check of that file on the
  rayon pool, and once the file has changed the check drops the failure, has
  the cache `forget` the path, whose layout it otherwise answers as refused
  without a stat, and repaints, so the next frame reads the photograph
  again. Image Detail says *Workspace file error:* over the error, which
  names the file and the key; the other panels draw it as an unreadable
  photograph. Nothing else is asked for and nothing repaints while the file
  stays as it is.
- **The image menu** asks only whether each photograph is decoded, with
  `keeps_every_tile`, and reads no pixel. The scene graph lays the menu out
  for every node on every frame, so the question allocates nothing and is no
  use for the eviction order, where `peek` would build a photograph of every
  tile and refresh every photograph's place in that order each frame:
  *Add image to tracks* is offered for an image whose photograph the cache
  holds, or whose file exists
  ([image_menu.rs](../../../crates/sfm-explorer/src/image_menu.rs)).

Because the key is a path, the cache is not touched when an edit renumbers a
node's images, and it is not cleared when a node or the whole scene is closed:
reopening the same file reuses the pixels, and the budget bounds the memory
([scene-graph.md](../../gui/scene-graph.md) § "Caches",
[document-model.md](../../gui/document-model.md)).

## Implementation notes

- **Concurrency.** The map is a `Mutex<HashMap<PathBuf, Arc<Slot>>>`, where a
  slot holds behind a mutex of its own whether one caller is making it, the
  photograph's layout once made or the remembered failure, and the tiles it
  keeps, each with whether it is used and the tick it was last asked for at;
  beside the mutex are a condition variable and the file stamp. Locks are
  taken map first: no caller that holds a slot's lock takes the map's. `get`
  holds the map lock only to find or insert the slot, and stats the file with
  it released. A caller that does not find every tile it asks for kept marks
  the slot as being made and decodes with no lock held, the tiles kept before
  staying readable meanwhile; a caller that finds it being made waits on the
  condition variable
  with `Condvar::wait_timeout` of `SLOT_WAIT_POLL`, looking at its own
  `Progress` after each wake, and stops with `GetError::Cancelled` when it is
  cancelled, leaving the decode to its maker. So two threads asking for one
  path decode it once, and the second waits for the first. Different paths
  decode at the same time. The tiles are kept, and the byte count and the
  eviction happen, under the map lock after a decode, not inside it. A tile
  the slot already keeps stays, and the decode's copy of it is dropped, so a
  caller already holding it and the cache share one. A decode whose slot left
  the map meanwhile (forgotten, cleared or replaced by a newer file) still
  returns its tiles to the caller, but the cache neither keeps nor counts
  them, and a slot that leaves the map drops its tiles. The workspace
  settings the cache has read are behind a lock of their own, taken with no
  other lock held and held while a workspace file is read, so callers that
  find a file changed at once read it once.
- **One decode of a tile, and one open of a file, at a time.** A read of an
  out-of-core photograph's tiles from its mip level files does not mark the
  slot as being made: reads of different tiles of one photograph decode at
  the same time. Instead, under the slot's lock, it claims the tiles it
  misses in the slot's set of claims (a coarse tile as level `K`'s, since
  one decode makes every coarse tile) and decodes them with no lock held. A
  read that misses a tile another read has claimed claims nothing: it waits
  on the slot's condition variable, as a whole decode's waiters do, polling
  its own `Progress` every `SLOT_WAIT_POLL` and stopping with `Cancelled`,
  and then looks again, finding the tile kept, or claiming it when the read
  that held it kept nothing (it failed or was cancelled, or its slot left the
  map). A read claims every tile it misses at once, and waits on tiles
  holding no claim. Opening a level's file entry is claimed the same way,
  so reads of two tiles of one level that find no entry open the file once;
  a read waits on a file claim holding its tile claims, but a read holding
  a file claim waits on nothing, so no two reads wait on each other. A claim is let go when its read ends, however it
  ends, after what it made is kept. A level of a mipmap held in memory made
  again by a build is not claimed: its read waits on the slot's build as a
  build's waiters do. On 32 threads, *Refine normals* over 300 points of
  `dino_dog_toy`, whose photographs are out of core, decoded 34 to 40 tiles
  and opened 11 to 13 file entries a second time without the claims, under
  a budget that holds every tile, and decodes and opens none twice with
  them; under a 100 MB budget, where tiles are evicted and decoded again,
  it decodes about a tenth fewer tiles.
- **Cancellation, and a maker that stops.** The maker looks at its
  `Progress` once more after the decode, before it cuts the tiles; when it
  is cancelled it cuts nothing, remembers nothing, leaves the slot as it
  found it and wakes the waiters, and the first waiter to take the slot's lock
  marks it as being made and decodes the photograph itself, while the others
  go on waiting. A slot is never left marked as being made by a caller that
  has stopped: the maker's hold on the slot is a guard that clears the mark
  and wakes the waiters when it is dropped unfinished, a panic included. The slot
  is not a `OnceLock` because a `OnceLock` cannot be abandoned once a thread
  has started to fill it, so its waiters could not stop, and a cancelled
  maker would have to finish.
- **The decode must not use rayon.** It runs while its slot is marked as
  being made. If it used rayon, a rayon worker waiting in a nested join could
  steal another `get_many` item for the same path, find that slot being made
  by its own thread, and wait on itself for ever. So the decode is
  `ImageU8::read_rgb` followed by cutting the tiles level by level
  (`cut_image` in
  [tiled_photograph.rs](../../../crates/sfmtool-core/src/camera/tiled_photograph.rs),
  which `TiledPhotograph::from_image` uses too), neither of which uses
  rayon's global pool, and the rayon parallelism is across paths in
  `get_many`.
  `read_rgb` is not always single-threaded: a decoder may start threads of
  its own and wait for them, but nothing it starts takes work from the
  global pool, so nothing can re-enter a slot. A change to the image
  decoders, or to the crate features they are built with, has to keep that
  so. For the same reason a caller
  already inside a rayon parallel loop calls `get` rather than `get_many`.
- **Counters.** A `get` that decoded nothing is a hit, whether a tile of the
  photograph was kept, the failure was remembered, or another thread's decode
  was waited on; each path of a `get_many` counts as one `get`. A read through a
  photograph `get` answered that finds its tiles kept is not counted; one that
  decodes is a miss and a decode. Every decode started is a miss, whether it
  succeeded, failed or was cancelled, and a `get` that stopped waiting because
  it was cancelled is neither. `peek` counts as a use for the eviction order but
  not as a hit. A decode is a miss that read the photograph's pixels, so a file
  whose header cannot be read, or that is refused as too large, is a miss but
  not a decode; a maker cancelled after reading the pixels counts one. A
  mipmap's build started is a miss, and one that finishes counts in
  `mipmaps_made`, never as a decode.

## Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| budget | `default_budget_bytes()`: physical memory / 4, clamped to 1-16 GiB; 4 GiB when unknown | bytes of photograph tiles kept before tiles are dropped, the unused first, then the least recently used; [photograph_cache.rs](../../../crates/sfmtool-core/src/camera/photograph_cache.rs) |
| `SFM_EXPLORER_PHOTOGRAPH_CACHE_MB` | unset | overrides the budget, in megabytes of 10^6 bytes (`BUDGET_ENV_VAR`) |
| build budget | `default_build_budget_bytes()`: physical memory / 4, clamped to 1-16 GiB; 4 GiB when unknown | estimated bytes of the whole decodes in progress on one cache at once (`PhotographCacheOptions::build_budget_bytes`) |
| `SFM_EXPLORER_BUILD_BUDGET_MB` | unset | overrides the build budget, in megabytes of 10^6 bytes (`BUILD_BUDGET_ENV_VAR`) |
| bytes per decode | 5 per pixel of the photograph | what a whole decode reserves on the build count (`WHOLE_DECODE_BYTES_PER_PIXEL`) |
| levels | `ImageU8Pyramid::full_levels(width, height)` = `floor(log2(min(width, height))) + 1`, at least 2 | depth of each photograph's tiles, from its size; [image.rs](../../../crates/sfmtool-core/src/camera/image.rs) |
| footprint samples | 9 × 9 | grid `view_could_see_patch` projects over the patch (`FOOTPRINT_SAMPLES` in [view_selection.rs](../../../crates/sfmtool-core/src/patch/view_selection.rs)) |

## Testing

- [photograph_cache/read_totals_tests.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/read_totals_tests.rs),
  what a detailed operation reports of its reads (§ "What an operation's reads
  cost"): two in-core photographs read through a cold cache report two whole
  decodes with their bytes, two reads of kept tiles, two assembled view-region
  pyramids and four reads of reused regions, and the same reads again through
  the warm cache report the kept tiles and no whole decode, each operation's
  totals its own; a run without detail carries no totals, reports no row and
  no message and reads the same pixels; a call inside another's reports once;
  a read the pool cannot hold is counted on the tile path and its tile as a
  kept-tile read; an out-of-core photograph's cold read of two tiles is one
  tile miss with two tiles decoded, their bytes, one file entry opened, two
  decodes and two cuts, the same tiles read again are kept, and a read of the
  coarsest stored level is one tile miss with one coarse level decoded, the
  bytes of every coarse tile, one decode, one cut and no file opened; and under a
  budget that keeps one tile, a tile read again after another pushed it out
  is counted as decoded again and its file entry as opened again.
- [photograph_cache/tests.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/tests.rs):
  each entry at the `full_levels` depth of its own size, a view shrunk 64 times
  read at level 6 by `BilinearMip` and `Anisotropic`, one decode per path under
  contention, every caller sharing its tiles, least-recently-used eviction
  within the budget of only the tiles the budget needs, finest level first, and
  a photograph that lost one answered by `get` without a decode and decoded
  again by a read of the tile it lost, the photograph just decoded kept whole
  over budget, a photograph whose tiles were evicted decoded again when read,
  remembered failures, a file that appears or is rewritten being decoded again,
  `forget` and `clear` releasing bytes,
  `get_many` order, tally and cancellation, budget 0 keeping nothing,
  `peek_state` telling a failure from no answer and not waiting on a decode
  in flight, `keeps_every_tile` answering before and after an eviction takes
  a tile and leaving the eviction order as it was, where `peek` changes it,
  a decode into a slot that left the map answered and not charged, `insert`
  cut as a decode is, the rule both default budgets share, from physical
  memory and each one's environment variable. The slot's tests hold a decode in progress through a hook the test build
  calls as a decode starts and as a caller starts to wait, and wait for
  every thread they start with a time limit, so a caller that never returns
  fails the test rather than hang it: a maker cancelled during its decode
  answers `Cancelled` and a caller waiting on it decodes in its place; a
  `get` and a `get_many` waiting on a held decode stop when they are
  cancelled, and the decode goes on for its maker; a maker that panics leaves
  the slot empty for the next caller, with its decode's share given back; and
  a cancelled decode is not remembered, with a budget or without one. The
  build budget's tests read the count through the same hook: `reserve_builds`
  grants what fits and one when none does, a decode larger than the whole
  budget and absurd sizes included; `try_reserve_build` never takes the count
  past the budget, from one thread or eight; a `get_many` over 20
  photographs never has more than three decodes in progress under a build
  budget of three decodes, the build count holding a reservation for every
  decode in progress as each starts, with a budget and without one;
  four `get_many` callers started together on the same 20 photographs never
  reserve more than the build budget plus one decode each, an invariant that
  holds whatever order their threads run in; two caches keep separate counts,
  and a decode adds only its own reservation; and a maker cancelled
  mid-decode gives its share back, and the `get` or `get_many` that decodes in
  its place reserves, the `get` holding nothing while it waits and the
  `get_many` member keeping its share.
- [photograph_cache/read_tests.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/read_tests.rs):
  a `get_many` over 20 photographs decoding each once in the read phase,
  every answer holding no tile, and reads of every answer decoding nothing
  more when the tiles fit the budget; a `get_many` over 20 photographs under
  a budget of three holding no tile, the cache within its budget, and reads
  of the photographs whose tiles went decoding them again with the same
  pixels; a read after eviction of a photograph whose file was removed
  failing with `NotFound` and of one whose file was rewritten failing with
  `Changed`, each naming it; a render cancelled while it decodes an evicted
  tile stopping with `Cancelled` and the next render reading it; and under a
  budget of 0 an answer holding every tile, two renders of it decoding the
  photograph once.
- [photograph_cache/workspace_tests.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/workspace_tests.rs):
  a photograph in a workspace whose `mipmap_options` is invalid refused by
  `get`, `get_many`, `request_layout`, `try_decode_tiles` and `get_tile`
  with the error naming the key and nothing decoded, with a budget and with a
  budget of 0; once the file is fixed the next `get` decoding the
  photograph's own pixels, and once it is broken again that photograph
  refused by `get`, by `get_many` and by a read through the photograph
  answered before, its tiles dropped; and the workspace file read once for
  five photographs of one root, once more when it is written again with the
  same object, which decodes nothing again, and once more for another
  object, under which every photograph is decoded again; and, in a
  workspace without the object and in one whose object holds the retired
  threshold of 4096 and qualities 80 and 90, a `get_many` reading a 1536 px
  photograph in core and making the mipmap of a 1537 px one, its files
  named at the workspace's qualities.
- [photograph_cache/mipmap_tests.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/mipmap_tests.rs),
  on 1600 x 200 synthetic JPEGs, over the 1536 px threshold, in a temporary
  workspace with tiles of 128, their mipmaps made with `build_mipmaps`: every tile,
  level and region of an out-of-core photograph whose mipmap is current equal
  to the same pixels of its files, a region-readable original's level 0 its
  region decode and a restartless one's its `-mip0`, with nothing decoded
  whole, with a budget and with a budget of 0, and the files counted as
  entries; the coarse tiles of a 2400 x 200 photograph read with tiles of 256,
  whose level `K` is 150 px wide, equal to those cut from `decode` of its
  file, every frame decoded for them at most 128 px wide; the coarse tiles
  outliving every other entry under a small budget; two reads missing the
  same tile at once decoding it once, the second waiting for the first, held
  in its decode, and answered the tile it kept; a read waiting on another's
  decode of the tile it misses stopping with `Cancelled` when cancelled, the
  decode going on for its reader; two reads of different tiles of one level
  that find no file entry opening its file once; a file replaced with
  another record after a kernel's read first opened it failing `get_tile` and a read through the photograph `get`
  answered with `Changed` naming it, the next `get_tile` answering
  `Changed` naming the photograph until a `get` makes the mipmap again,
  writing nothing over the new files, and reads them, and a changed
  original failing that
  read with `Changed` naming the original, under a budget too small to keep
  a file and under a budget of 0; an in-core photograph of the same
  workspace read as before; `request_layout` answering `Building` without a
  current mipmap, `peek_tile` answering `Building` for its tiles with a
  budget, and the out-of-core layout, of the in-core one's levels, sizes and
  grid, once a `get_many` has made the mipmap; `request_layout` cancelled
  while its check hashes the original answering `Cancelled` and keeping no
  layout, the next request finding the mipmap current, with a budget and
  with a budget of 0; and a panel's decode of an
  out-of-core photograph whose mipmap is missing, replaced with another
  record or missing its level-1 file after its first tiles were answered
  decoding nothing in core: answering `Changed` and leaving the photograph
  `Building` (under a budget of 0, reading the rebuilt files as they are),
  and making no mipmap; and `reads_without_waiting` false before a `get`
  and while its build or decode runs, true once the slot reads the mipmap's
  files or keeps the in-core decode's every tile, false for a mipmap held
  in memory because its directory is blocked, and false under a budget
  of 0.
- [photograph_cache/build_tests.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/build_tests.rs),
  on the same synthetic photographs: `get_tile`, `get_level` and
  `view_region_pyramid` of a photograph with no mipmap answering `Changed`
  and making nothing; a `get` making a missing mipmap, and a stale one after
  its original changed, and answering the pixels of its files with nothing
  decoded whole, with a budget and with a budget of 0, for a region-readable
  original and one with a `-mip0`; a panel's decode of a photograph with no
  mipmap answering `Changed` and leaving it `Building`, and a `get_many`
  then making the mipmap, reporting no build phase, after which the layout
  is `Known`; two threads asking for one path making one
  mipmap, the second waiting with nothing reserved; a maker cancelled during
  its encodes stopping within one level, the coarsest file not yet written,
  and the waiter that takes over making only the levels not written; a
  build's phases reported through the caller's `Progress`; five builds
  behind a blocked mipmap directory under a budget of three photographs'
  files, the bytes kept after each `get` within the budget and one
  photograph's files, no build made again while each is read, a panel's
  read of a level evicted since answered from a decode in core and making
  nothing, a kernel's read of it making the build again once and reading
  the same pixels, and one warning for each photograph; and a photograph
  whose slot left the map making its in-memory build again once and
  holding it for its later reads; under a budget of 0, a panel's read of a
  photograph whose build was held in memory answered its in-core layout and
  tiles from a decode in core, three times, with one build; and a file a
  read found missing made again by the next `get_many` rather than taken as
  current from the coarsest file, twice when it is deleted twice, and twice
  when it is rewritten twice with the same bytes that do not open as the
  level, the photograph readable after each; and a file left as it was by the build,
  its record current and its scan spoiled, found not current again making
  the photograph unreadable, with no further build, until `forget` drops
  it; each under a budget too small to keep a file and under a budget of 0.
  A build held once it has published the coarsest level answering
  `layout` as `Building` with that level, before any file is written: the
  layout the finished mipmap is read under and one tile of each of levels
  `K` to the last, equal to the coarse tiles the written files give and
  kept through a panel's header read and tile ask meanwhile, the
  value `COARSEST_PUBLISHED` reported once through `get_many`'s `Progress`,
  and the photograph `Known` with no coarsest level once the build ends,
  with a budget and with a budget of 0. `get_many`'s counts of `images` and
  values `mipmaps_made` arriving in order from four workers making four
  mipmaps, through a sink that holds an earlier one longer than a later
  one.
  The `get_many` tests, on smaller 96 x 64
  photographs where they make many mipmaps: a `get_many` over 20
  photographs with no mipmap making them in groups that never pass a build
  budget of three builds, every build reserved as it starts, its tally and
  its `Progress` value `mipmaps_made` counting the 20, with a budget and
  with one of 0; a `get_many` over a photograph whose mipmap is current, one
  with none, an in-core photograph and a missing file reading the first from
  its files with nothing reserved on the build count, counting one of each
  in its tally, and a second call reusing all three, or under a budget of 0
  reading both out-of-core ones from their files and decoding the in-core
  one again; and a `get_many` that finds a build in progress by another
  caller waiting on the slot, keeping its share, rather than start a second,
  and counting the photograph as reused. `build_mipmaps` over a photograph
  with no mipmap, one whose mipmap is current, an in-core photograph and a
  missing file making the one mipmap, naming each path in its list of the
  report and decoding nothing whole, the in-core photograph included, then
  finding both mipmaps current on a second call, with a budget and with one
  of 0; a photograph over the threshold in no workspace named in core with
  no mipmap directory written; and a cancelled call answering
  `Cancelled` and making nothing.
- [photograph_cache/pixels/tests.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/pixels/tests.rs),
  on the same synthetic photographs, one in core, one region-readable and
  one with no restart markers: `read_layout` answering the layout `get`
  answers and the region answer, before the mipmap is made and after,
  making none, and a photograph outside every workspace in core;
  `read_layout` reading the original of a missing mipmap as the phase
  `read original` and no phase once the mipmap is current, and answering
  `Cancelled` when cancelled before the call or during that phase; every level
  read whole, its first and last tiles and a region across four tiles equal
  to what a kernel samples from the same file through another cache, a
  `Bilinear` render at level 0 and a `BilinearMip` render pinned to each
  level by its scale, with a budget and with one of 0, and in core level 0
  the file's own decode; a read making a missing mipmap and reporting
  `mipmaps_made` once, a second read of the current files making nothing;
  and a level, rectangle or tile the photograph does not have and an empty
  rectangle refused as `OutOfRange` naming it, a missing file as `NotFound`
  to the reads and to `read_layout`, an invalid `mipmap_options` as
  `Workspace` to both, and a cancelled read as `Cancelled`.
- [bench/tests/bulk_budget.rs](../../../crates/sfmtool-core/src/bench/tests/bulk_budget.rs),
  bulk kernels on one thread over six photographs written to a temporary
  directory: *Refit all points* under a budget of one photograph and under
  one smaller than a photograph's level 0 completing with the answer of a
  budget every tile fits in, the cache counting every decode; under a budget
  of four photographs, each photograph decoded once in the read phase and at
  most once more for each reference image whose points it sees, the points by
  index decoding more; and a render's decode kept whole only under half the
  budget: the stored bitmaps' whole-cloud render under a budget of two and a
  half photographs decoding each photograph at most once in its renders, and
  the refit under a budget of one decoding fewer times than there are
  observations.
- [photograph_cache/tiles/tests.rs](../../../crates/sfmtool-core/src/camera/photograph_cache/tiles/tests.rs):
  a layout read from the header with nothing decoded, and every tile of
  every level, a region and every level equal to the pixels of the pyramid
  the cache decoded the photograph into before it kept tiles, each tile with
  its border as Image Detail cut it, through a panel's decode, a peek and a
  kernel's read, the photograph `peek` answers being made of the tiles the
  cache keeps and the one `get` answers reading them, with the cache's
  layout and tile size; a request
  for one tile decoding the photograph once and keeping its other tiles as
  unused, which a kernel's read of another tile is answered from and which
  go first when the budget needs room, before tiles asked for earlier; a
  tile evicted and asked for again decoding its photograph again, counted
  as a miss and a decode, with the same pixels; under a budget of 0 and one
  smaller than the photograph's level 0, a panel's request answered its
  tiles, kept over the budget and answered again with no decode under the
  smaller budget; a key, level or region the photograph
  does not have refused with `OutOfRange`, a panel's decode refusing it
  before it reserves or decodes; an unreadable photograph answered and
  remembered, and `forget` and `clear` dropping a layout; the layout of a
  held photograph following its decode, and a cache of budget 0
  keeping layouts; a panel's decode refused by `try_reserve_build` decoding
  and reserving nothing and decoding once the other reservation is given
  back, with a budget and without one, and under a build budget of 0 a panel
  decode refused while another decode is reserved and granted when the
  count is idle; a panel's decode answering `Busy` at once, with no
  wait and no reservation, while another caller's decode of the same path is
  held in progress (the test bounds that thread with a time limit); one that
  loses the slot after it reserved giving the reservation back; and panel
  decodes from eight threads over 20 photographs never taking the count past
  a build budget of three decodes, with a budget and without one; and each
  of the four calls that can decode a whole photograph, cancelled during its
  decode, answering `Cancelled` with nothing reserved or remembered, the next
  call decoding, with a budget and without one; and a held photograph's
  layout answered as the same `Arc` while its size stays the same and as a new
  one once a photograph of another size is held.
- [view_selection/tests.rs](../../../crates/sfmtool-core/src/patch/view_selection/tests.rs):
  the cull on a camera behind the patch, one the patch faces away from, a
  footprint off frame or partly in frame, a point at infinity, a footprint that
  does not fully project, a view that only a surface's heights bring into
  frame, and a selection that is identical when the culled views are
  placeholders.
- In the viewer: [bench/tests.rs](../../../crates/sfm-explorer/src/bench/tests.rs)
  (the geometry search reads only the images that could see the patch, and,
  for a measured track, an image that only its surface reaches into),
  [state/edits/tests.rs](../../../crates/sfm-explorer/src/state/edits/tests.rs)
  (a second step reads nothing from disk, an unreadable photograph refuses the
  step, deleting an image keeps the decoded photographs, and the conversion to
  embedded patches failing with the read's error, naming the file, and
  pushing no version when a photograph is removed after its tiles were
  evicted),
  [state/open/tests.rs](../../../crates/sfm-explorer/src/state/open/tests.rs)
  (a second open reads the photographs from the cache, and an open fails
  with the read's error, naming the file, when a photograph is removed after
  its tiles were evicted),
  [state/photograph_requests/tests.rs](../../../crates/sfm-explorer/src/state/photograph_requests/tests.rs)
  (Image Detail's layout and tiles each read once, off the calling thread,
  with a budget and with a budget of 0, their tasks run from a queue the
  test steps on a thread of its own bounded by a time limit; a decode
  refused by the build budget ending at once while the other reservation is
  held, asked again on the next look and decoding once it is given back; a
  failed decode answered as unreadable and not decoded again until its file
  changes, five such photographs looked at in turn under a budget of 0
  neither decoded again nor repainted for; tiles answered for a view that
  moved on dropped; a key the photograph does not have reading the
  layout again; tiles asked for ahead handed over with no second decode; the
  3D background's level read once, off the calling thread, with a budget and
  with a budget of 0, built from the tiles with one call to the cache and
  equal to the level of the pyramid the cache decodes; a level read
  answering `Busy` asked again on a later frame and read once the
  reservation is given back; a level read waiting behind a
  tile decode of the same photograph, and a level not taken dropped when
  another is asked for; a level read against a layout the file no longer
  has reading the layout again; a failed level read not decoded again; a
  render from peeked tiles run once they are all there, nothing decoded on
  the calling thread, with a budget and with a budget of 0; a render
  that asks for nothing starting no read and no check of a failed file;
  Image Detail, Track View and the 3D background, asking over many looks
  for an out-of-core photograph whose mipmap is missing and for one whose
  level-1 file is removed after Image Detail's tiles were answered, under a
  budget of 0 and one smaller than the photograph, asking for no tile of it
  while it is `Building`, queueing it once for *Build mipmaps*, no task of
  theirs making a mipmap, each drawing it once one run of the task has made
  it, none answered as unreadable, and the looks starting no more tasks and
  repaints than the reads need; twenty panels adding their twenty
  photographs to the one list, each once and at the front, with nothing
  decoded or made; a photograph *Build mipmaps* cannot make answered as
  unreadable and not queued again until its file changes, under a budget of
  0; a render of an out-of-core photograph without a mipmap answered as
  `Building`, asking for no tile, queued once by a read that asks and not by
  one that only looks, and run once the task has made the mipmap; and a
  photograph of a workspace whose `mipmap_options` is invalid answered as a
  workspace file error naming the key, found by the header read and by a
  decode of a photograph read before the file broke, decoded no more and
  repainted for no more, and read again once the file is fixed, and one
  queued for *Build mipmaps* whose workspace file breaks before its build
  runs answered the same way and read, queued and made once the file is
  fixed, with a
  budget smaller than the photograph and one of 0),
  [state/build_mipmaps/tests.rs](../../../crates/sfm-explorer/src/state/build_mipmaps/tests.rs)
  (the task in the fast queue, one chunk of as many photographs as the build
  budget fits a run, queued again while its list is not empty, running while
  a slow task locks the node on screen and pushing no version; a run
  displaced by an asked-for task putting its chunk back at the front,
  holding nothing on the build count, and taking it first once queued again;
  a kernel's `get_many` and a run over the same photographs making each
  mipmap once between them; and a run waking the viewer once for each
  coarsest level it publishes, and not at all over current mipmaps),
  [image_detail/tests.rs](../../../crates/sfm-explorer/src/image_detail/tests.rs)
  (the spinner with *Building mipmap…* drawn while the photograph waits,
  with no tile asked for and the photograph queued once, and the photograph
  drawn once the task has made it; a run held once its build has published
  the coarsest level, the panel drawing that level under the spinner over
  the level-0 pixels it covers, uploaded once, asking for no tile, under a
  budget smaller than the photograph and one of 0; and a click on that
  level selecting the point under it and a right-click opening the menu at
  its level-0 pixel, as on the photograph; and a photograph of a workspace
  whose `mipmap_options` is invalid drawn as *Workspace file error:* over
  the error naming the file and the key, asking for nothing and repainting
  nothing, with a budget smaller than the photograph and one of 0),
  [image_detail/photograph_tiles/tests.rs](../../../crates/sfm-explorer/src/image_detail/photograph_tiles/tests.rs)
  (two panels showing one photograph ask for its layout and its tiles once,
  neither decoding as it draws, with a budget and with a budget of 0; the tiles
  asked for ahead of an image switch are the ones the next image draws; a
  switch keeps drawing the previous image until the new one's overview has
  landed, and the first image says it is loading until then),
  [scene_renderer/upload/tests.rs](../../../crates/sfm-explorer/src/scene_renderer/upload/tests.rs)
  (the camera-view background's photograph read off the calling thread and
  drawn once it lands, with a budget and with a budget of 0, and an
  unreadable one's header read once; and the coarsest level a held run of
  *Build mipmaps* has published drawn as the background, its texture
  coordinates scaled for it, copied into a texture once and kept while the
  photograph's own level loads once the run ends, under a budget smaller
  than the photograph and one of 0),
  [track_table_panel/tests/crop.rs](../../../crates/sfm-explorer/src/track_table_panel/tests/crop.rs)
  and [measurement_view/tests/crops.rs](../../../crates/sfm-explorer/src/measurement_view/tests/crops.rs)
  (a crop whose tiles are not there drawn as loading, its photograph asked
  for once and nothing decoded as it draws, with a budget and with a budget
  of 0 for Measurement View, and drawn once they land; and a crop whose
  photograph waits for its mipmap drawn as a spinner with *Building
  mipmap…*, which the Track Table's hover says too, asking for no tile and
  queueing the photograph once, and cut once the task has made the mipmap,
  under a budget smaller than a photograph and one of 0),
  [track_view/body/tests/region_reads.rs](../../../crates/sfm-explorer/src/track_view/body/tests/region_reads.rs)
  (rows whose photographs wait for their mipmaps drawing a spinner with
  *Building mipmap…* in their tile and crop cells and on hover, asking for
  no tile and queueing each photograph once, then read with a few reads
  once the task has made the mipmaps, under a budget smaller than a
  photograph and one of 0), and
  [scene_graph/tests.rs](../../../crates/sfm-explorer/src/scene_graph/tests.rs)
  (closing everything keeps the photographs).

## Non-goals

- **Display thumbnails** of in-core photographs keep their own decodes,
  made once per open, outside the cache. An out-of-core photograph's is
  read through `coarsest_level` (§ "Layouts and tiles"), whose one small
  file the cache keeps as it keeps any tile.
- **No cache on disk.** Tiles are cut from the JPEGs in each session. A
  large photograph's reduced levels are stored as
  [mip level files](mipmaps.md), which the cache reads and makes
  (§ "Out-of-core photographs"), but it keeps no tile on disk.
- **The budget and the build budget are set only by their environment
  variables** (or a caller's `PhotographCacheOptions`), not in the viewer's
  UI.

## Open questions

- Whether the budget should be a setting in the viewer's UI.
- Whether the MCP surface should report the cache's `stats`, for example in
  `get_scene`, beyond the phase notes.
