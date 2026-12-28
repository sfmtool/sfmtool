# The matching sources near a pixel

A person looking at one photograph of a reconstruction can point at a pixel
and ask what the other photographs agree is there, or near there. Before that
can be answered, something has to propose candidates: points close to the
pixel in that photograph that several photographs see, each with where every
photograph sees it. The **matching sources** do this, each from a different
kind of evidence: the reconstruction's own points, the clusters of matched
keypoints, keypoints matched along their rays, and the SIFT index's
constellation query. Every source returns the same shape, a **nearby
candidate**: a 3D point, its sightings (the queried photograph's first), how
far it sits from the pixel, and how well its sightings meet. Nothing is
written to the reconstruction.

The sources are the first step of the track-at-pixel harness's anchor finder
([`scripts/track_at_pixel/anchors.py`](../../../scripts/track_at_pixel/anchors.py),
`from_tracks`, `from_clusters`, `from_guided`, `from_constellation`), where
they were designed and measured; core combines them in
[nearby-tracks.md](nearby-tracks.md). A
candidate is a hypothesis, not a decision: near a pixel the scene can hold
surfaces at very different depths, and grouping the candidates by the
[distance ranges](distance-range.md) their sightings allow is a later step.

## Rust API

The sources live in
[`bench/nearby/`](../../../crates/sfmtool-core/src/bench/nearby.rs), one file
each, with the shared shape in
[`candidate.rs`](../../../crates/sfmtool-core/src/bench/nearby/candidate.rs),
all re-exported from `sfmtool_core::bench`: the points in
[`points.rs`](../../../crates/sfmtool-core/src/bench/nearby/points.rs), the
clusters in
[`clusters.rs`](../../../crates/sfmtool-core/src/bench/nearby/clusters.rs),
guided matching in
[`guided.rs`](../../../crates/sfmtool-core/src/bench/nearby/guided.rs) and the
constellation in
[`constellation.rs`](../../../crates/sfmtool-core/src/bench/nearby/constellation.rs),
bound as `sfmtool.bench.nearby_points`, `nearby_cluster_tracks`,
`guided_matches` and `constellation_seeds`.
The triangulation the sources share is
[`triangulate.rs`](../../../crates/sfmtool-core/src/bench/nearby/triangulate.rs),
public as `triangulate_sightings`, and `read_sift_files`, in `guided.rs`, reads
the keypoints and descriptors that guided matching and the constellation take.

```rust
pub fn nearby_points(
    edited: &EditedReconstruction,
    views: &[ProjectedImage<'_>],
    image: u32,
    pixel: [f64; 2],
    options: &PointsOptions,
    progress: &Progress<'_>,
) -> Result<Vec<NearbyCandidate>, NearbySourceError>;

pub fn nearby_cluster_tracks(
    views: &[ProjectedImage<'_>],
    clusters: &MatchesClusters,          // the cluster-patches .matches, indexed onto the images
    image: u32,
    pixel: [f64; 2],
    options: &ClusterTracksOptions,
    progress: &Progress<'_>,
) -> Result<Vec<NearbyCandidate>, NearbySourceError>;

pub fn guided_matches(
    views: &[ProjectedImage<'_>],
    source: &GuidedSource<'_>,           // keypoints, descriptors, rays
    image: u32,
    pixel: [f64; 2],
    options: &GuidedOptions,
    progress: &Progress<'_>,         // counts the other images
) -> Result<Vec<NearbyCandidate>, NearbySourceError>;

pub struct GuidedSource<'a> {
    pub keypoints: &'a [ImageKeypoints],     // every image's .sift keypoints
    pub descriptors: &'a [ImageDescriptors], // the same images' .sift descriptors
    pub rays: &'a KeypointRays,              // camera-frame rays, built on first read
}

pub fn read_sift_files(
    paths: &[PathBuf],                   // one .sift path per image, in its order
    progress: &Progress<'_>,             // counts the files read, as `image`
) -> Result<(Vec<ImageKeypoints>, Vec<ImageDescriptors>), ReadSiftFilesError>;

pub struct ReadSiftFilesError {
    pub path: PathBuf,                   // the file whose read failed or was cancelled
    pub source: SiftError,               // names the file; SiftError::Cancelled when cancelled
}

pub fn constellation_seeds(
    edited: &EditedReconstruction,       // for the image's name
    views: &[ProjectedImage<'_>],
    index: &SiftIndexSource<'_>,         // the SIFT index and every image's keypoints
    image: u32,
    pixel: [f64; 2],
    options: &ConstellationSeedOptions,
    progress: &Progress<'_>,         // passed to each search_descriptors
) -> Result<Vec<NearbyCandidate>, NearbySourceError>;

pub fn triangulate_sightings(views: &[ProjectedImage<'_>], sightings: &[(u32, [f64; 2])])
    -> Option<RayMeeting>;               // { position, errors_px }

pub struct NearbyCandidate {
    pub source: NearbySource,            // Points | Clusters | Guided | Constellation, never FarField
    pub id: Option<u32>,                 // the point, the cluster, the keypoint row
    pub position: Vector3<f64>,          // world coordinates; a unit direction for a bearing
    pub at_infinity: bool,               // a point at infinity, from Points only
    pub sightings: Vec<(u32, [f64; 2])>, // (image, pixel), the queried image's first
    pub errors_px: Vec<f64>,             // each sighting's reprojection error
    pub query_pixel: [f64; 2],           // its sighting in the queried image
    pub distance_px: f64,                // from the pixel asked about
    pub max_reproj_px: f64,
    pub max_ray_angle_deg: f64,          // widest angle between two sightings' rays; 0 for a bearing
    pub depth: f64,                      // along the queried camera's axis, or a panorama's distance; infinite for a bearing
    pub point: Option<u32>,              // the reconstruction's point, for Points
}

impl NearbyCandidate {
    pub fn n_views(&self) -> usize;
    pub fn image(&self) -> u32;                                  // the queried image
    pub fn ray_distance(&self, views: &[ProjectedImage<'_>])
        -> Result<f64, DistanceRangeError>;                     // infinite for a bearing; NoSuchImage off `views`
    pub fn range(&self, views: &[ProjectedImage<'_>], tolerance_px: f64)
        -> Result<[f64; 2], DistanceRangeError>;
}

pub enum NearbySource {
    Points, Clusters, Guided, Constellation,
    FarField,                            // the far-field sweep's readings, in the depth layers
}

pub enum NearbySourceError {
    NoSuchImage { .. }, PixelOffImage { .. }, InputMismatch { .. }, RowMismatch { .. },
    ConstellationQuery(String),
    Cancelled,
}
```

**Why one shape for every source.** The step after the sources compares
candidates from all of them: it asks which distances along the pixel's ray
each allows and which agree. It needs the same few things from each, and
nothing a source knows beyond them, so the sources meet in one struct rather
than one type each. `id` is what the source names a candidate by, and `point`
is kept apart from it because only an existing point is one the bench must not
commit again.

**Why `NearbySource` also names the far-field sweep.** The
[depth layers](depth-layers.md) group the [far-field sweep](far-field-sweep.md)'s
readings beside the sources' candidates and say which of them each layer
member came from, so one enum names all five. `FarField` is never on a
`NearbyCandidate`, since the sweep is not a matching source, and
[nearby-tracks.md](nearby-tracks.md) refuses it as one of the sources to run.

**Why the queried image's sighting first.** A candidate becomes a bench track
whose observation 0 is the queried pixel's, and the range is measured along
that sighting's ray, so both read the first sighting. A source that
finds sightings in another order moves the queried one to the front, with its
error.

**Why the range is a method and not a field.** A range is the
[distance range](distance-range.md) of the sightings along the query pixel's
ray, at the distance the candidate's point is along it (`ray_distance`), and
its classification depends on the reconstruction's camera spread and the
finder's thresholds. `range` is the one call that turns a candidate into
`distance_range`'s arguments, so the caller that compares candidates computes
the ranges when it needs them.

**Why each source takes exactly its inputs.** A source whose input is missing
(no `.matches` clusters, no `.sift` files) is skipped, not refused, by whoever
combines the sources. Taking each input as a plain reference makes a missing
one impossible to pass, and leaves the skipping, and saying so, to that
caller. The points source reads only the reconstruction and the views'
cameras, the clusters source only the clusters and the cameras. The
constellation takes the same `SiftIndexSource` that
[track-at-pixel](track-at-pixel.md)'s constellation member reads, and runs the
same `search_descriptors` from a one-sighting cluster seeded at the pixel, so
the two find the same images for a pixel.

**Why every input is counted.** Each source checks that each
per-image input it takes has one entry per image of the
reconstruction, and refuses one that does not with `InputMismatch` naming it.
For the constellation that includes the forest's rows, which are matched to the
reconstruction's images by name
([gui/sift-index.md](../../gui/sift-index.md) § "Rows and images"): rows matched
to more images than `views` would name images with no camera. A forest with a
row for none of the images, as one that records no source images, counts as
covering none. What a query finds in a row that is no image of the
reconstruction is left out.

**Why each source takes a progress.** Guided matching loops over every other
image, building each one's keypoint rays the first time it is read, and the
constellation query searches the SIFT index once per pixel it queries from,
so a source can run long on a large capture. Each takes the `Progress` its
caller runs it under, which for [nearby-tracks.md](nearby-tracks.md) is the
phase it opens for the source, and stops with `Cancelled` when it is
cancelled: the points source checks it before indexing the observations and
before each point it vets, the clusters source before each cluster, guided
matching before each other image, which it also counts (`image`), and the
constellation before each query, passing `search_descriptors` an equal share of
it per query, which reports its `query index` phase into that and checks it
inside the search.

**Why guided matching reads the `.sift` descriptors.** Guided matching compares
the descriptor of each keypoint near the pixel with those of the keypoints in
every other image whose rays pass close to its own, which are spread over the
whole of each image and change with every query. The SIFT index holds the same
descriptors, but it stores them by corpus feature, in its own order, and
reaching one image's rows through it means a pass over the whole origin table
per image (`FeatureSources::image_feature_ids`), for every image, on every
query; an index may also hold only part of an image's features, which would
make the matches depend on how the index was built rather than on the
photographs. The `.sift` files hold each image's descriptors row for row with
the keypoints every source already reads, so `ImageDescriptors` is read from
them once per capture and kept, 128 bytes a keypoint, as `ImageKeypoints` is.
`ImageDescriptors::new` refuses bytes that are not a whole number of 128-byte
rows (`DescriptorRowsError`).
The rays through the keypoints are kept too: in the camera's frame they depend
on the lens and not the pose, so `KeypointRays` builds each image's the first
time it is read and a query turns them into the world frame with the pose it
holds, rather than undistorting every keypoint of every image per query.

**Why one read of the `.sift` files.** The Python binding and the viewer both
read every image's `.sift` file before a query, so `read_sift_files` does it for
both: it reads the files in parallel into the two columns, counts them in
`progress` (`image`, from 0 up to the number of paths), and checks it for
cancellation before each file and between the entries of one. The count runs
over the whole range `progress` was given, so a caller with work after the read
hands it a share of its own (`split`). It returns the first read that fails with
the file's path, and leaves what a failure means to the caller, because the two
differ: the binding raises, and the viewer warns and runs the sources that need
no `.sift` file. The files are read at once, so when several cannot be read,
which one is named can differ from run to run.

**Why the triangulation is public.** Every source but the points builds its
candidate by meeting rays and reading how far each sighting is from the point,
and the step that joins the sources' sightings into a track does the same.
`triangulate_sightings` is that one computation, returning the errors with the
point because every caller judges the point by them.

```rust
use sfmtool_core::bench::{nearby_points, PointsOptions};
use sfmtool_core::progress::Progress;

let found = nearby_points(
    &edited, &views, image, pixel, &PointsOptions::default(), &Progress::none(),
)?;
for c in &found {
    let range = c.range(&views, 1.0)?;
    println!("{} {:?}: {} views, {:.1} px away, {:?}",
             c.source, c.id, c.n_views(), c.distance_px, range);
}
```

## The sources

### The reconstruction's points

The points observed within `radius_px` (40) of the pixel in the queried
image, nearest first, are the strongest candidates: a solver already agreed on
them. A point is kept when it has `min_views` (2) or more observations and
every observation lies within `max_reproj_px` (2) of where the point projects
in its image; at most `max_points` (8) are kept, the nearest. A point at
infinity is kept too, as a bearing: `at_infinity` set, `position` its unit
direction, its distance along the ray and its depth infinite and its ray angle
zero, as a far-field reading at infinity has them. Leaving it out would let a
track the far-field sweep rebuilds on its observations go on the bench as a new
point, since only the points source's tracks are compared with the
reconstruction's points ([nearby-tracks.md](nearby-tracks.md)). The
candidate's sightings are the point's observations, its first in the queried
image leading, and it sits at that observation's keypoint. The
points are read through the `EditedReconstruction` the caller holds, so a
point the version has deleted, the harness's held-out one, is never found.

### The clusters

A cluster-patches `.matches` file groups every image's keypoints that the SIFT
index matched into clusters, and refines each cluster's members against a
reference, marking each kept or rejected. The clusters with a member within
`radius_px` (48) of the pixel in the queried image, nearest first, up to
`max_clusters` (16), are vetted as candidates. The member in the queried image
is the cluster's nearest there, and must be one the `members` policy admits:
`any` (the default) admits the reference, the kept, every member rejected
after it was measured (for a low ZNCC, a large shift, or by either gate at the
refined shape, `rejected_unlocalizable_refined` and
`rejected_unlocalizable_cells`), and the unevaluated, letting the
triangulation drop the bad ones; `kept` admits only the reference and the
kept. In every other image
the cluster contributes one admitted member, the reference or a kept one
first, then the one whose ZNCC against the reference is highest, in the order
the images are first met in the cluster. The members are then triangulated,
dropping the worst (below). The candidate names its cluster in `id` and sits at
its queried member.

### Guided matching

The keypoints of the queried image within `radius_px` (24) of the pixel and
further than `skip_px` (none by default), up to `max_keypoints` (8), nearest
first, are each matched in every other image. With the cameras posed, a
keypoint's match lies on a keypoint whose ray passes close to its own: for
each keypoint of the other image, the two rays' closest approach is found, and
the keypoint is a candidate when that point is in front of both cameras and
the gap between the rays there, in px of either image (the gap times the focal
length over the distance along the ray), is at most `epipolar_px` (2). Among
the candidates the nearest descriptor is the match when its distance is at
most `ratio` (0.8) of the second nearest's (a lone candidate passes) and at most
`max_distance` (250). Each keypoint's matches are triangulated with it,
dropping the worst (below). A match that passed the ratio test and is further
than `max_distance` but within `loose_distance` (400) is then added, the lowest
ratio first, when the triangulation with it still meets every sighting within
`max_reproj_px`: a match the descriptor alone would not accept is accepted
when the geometry agrees with it. A keypoint with `min_views` (2) or more
sightings is a candidate, named by its row and sitting at the keypoint.

The descriptor distance is Euclidean, computed as the harness computes it in
32-bit floats: the sum of squared differences of two 128-byte descriptors is an
integer below `2^24`, so it is exact, and only the square root rounds. The
ratio and the two distance bars are compared in 32 bits as well, as NumPy
compares a 32-bit value with a Python float.

### The constellation

A pixel someone points at is not a keypoint, so its own descriptor matches
nothing, but the keypoints around it are, and another photograph of the same
surface holds them under a locally affine warp. The SIFT index's constellation
query (the bench's descriptor search, [editable-track.md](editable-track.md))
asks the index about the queried image's keypoints within the radius that
holds about `target` (50) of them, and keeps each other image whose matches
agree on one warp with `min_inliers` (6) or more; the warp carries the pixel
into that image. The pixel and the carried positions are triangulated,
dropping the worst (below), with the looser `max_reproj_px` of 3, since the
carried positions are the warp's predictions and not refined. The cluster
refinement is not used to read them: on a grazing surface it rejects the true
matches. A query whose radius holds no keypoint the index knows gives nothing,
as one that finds no other image does. One that cannot be made, because the
index cannot be read or `seed_radius_px` gives the seeded cluster no patch
shape, is refused with `ConstellationQuery`, so a damaged index is not taken
for a pixel nothing matches. The query from the pixel gives at most one
candidate, sitting at the pixel with no `id`. With `at` set to `Keypoints`, the query is also made from
each of the `lateral_max` (4) keypoints nearest the pixel within
`lateral_radius_px` (24) and further than 1 px, each giving a candidate named
by its row and sitting at it.

### Triangulating and dropping the worst

The sightings' rays are met in the least-squares sense: the point minimising
the sum of squared distances to the rays, the solution of
`Σ (I − d dᵀ) x = Σ (I − d dᵀ) c` over each sighting's camera centre `c` and
ray `d`. There is no point when a sighting's image is not one of the views,
when the system is singular (all rays parallel), or when the point lies behind
a sighting's camera or outside its lens. Each sighting's
error is the pixel distance from where the point projects in its image. A set
of sightings is accepted when every error is within `max_reproj_px`; otherwise
the worst sighting, the first of the largest, is dropped and the rest are
met again, while three or more remain. The queried sighting is never dropped:
when it is the worst, the set gives no candidate, since a point the queried
image disagrees with is not near the pixel.

## Implementation notes

**The projection is the harness camera's.** Errors are measured with
`ViewCamera::project_homogeneous`, as [distance ranges](distance-range.md) are.
Under it a wide-angle lens sees past 90 degrees off its axis, in the points
source and in the triangulation the other sources share. A point a camera
cannot see has an infinite error in the points source, so it is left out, and
is no point in the triangulation.

**Parity with the harness.** The harness selects the sources'
implementation with `sources_impl` (`"rust"` by default, `"python"` for the
reference). On both ground truths, full and empty passes, with every source run
and with the default stopping rule, the two give identical summaries and rank-1
lines, and every source returns the same candidates with the same sightings,
with one exception, of order and not of logic. The points source differs in
10 of 22 661 Kerry Park candidates (6 queries): two points share a keypoint,
so they are the same distance from the pixel, and the nearest-first order of
the tie follows the spatial index, which the harness builds over every point
and core over the version's live ones; where the cap of eight falls between
the two (2 of the 6 queries), each keeps a different one. Its points at
infinity, 1370 of the candidates, and seoul_bull's 32 are the same in both.

Guided matching's keypoints near the pixel can share a position too, as
SIFT's do when it finds two orientations at one place. Both implementations
keep tied keypoints in row order (the reference sorts stably), so where the
cap of eight falls between two they keep the same one.

The numbers differ in the last bits: depth, errors and ray angle from the
rotation matrix being built from the quaternion by a different formula and
products summed in a different order, and the triangulated points in the
eighth significant digit or later, the sixth for the worst (two rays 0.003
degrees apart meeting 9 km out), because the least-squares system of nearly
parallel rays is ill-conditioned and the harness solves it with LAPACK and core
with nalgebra's LU. The layers' keys and confidences differ by as little in
turn.

The comparison and the costs below were measured when the triangulation, in
both implementations, refused a point past 90 degrees off a fisheye's axis.
Kerry Park's queries now find more tracks and take longer.

**Cost.** Mean milliseconds a query, full pass, every source run, Python
against core through the binding:

| Source | seoul_bull | Kerry Park |
|--------|-----------:|-----------:|
| points | 2.5 → 0.36 | 12.7 → 0.58 |
| clusters | 9.1 → 0.87 | 9.3 → 0.85 |
| guided | 48 → 5.8 | 115 → 11.4 |
| constellation | 18.3 → 16.8 | 34.5 → 32.3 |

The constellation's time is the index query, `search_descriptors`, which the
harness's Python called in core already.

## Parameters

Each source's options are a struct whose defaults are the harness's
`DEFAULTS`, named without the flat dictionary's prefix.

| Parameter | Default | Harness | Meaning |
|-----------|---------|---------|---------|
| `PointsOptions::radius_px` | `40.0` | `track_radius_px` | how far from the pixel a point's observation may be |
| `PointsOptions::max_points` | `8` | `track_max` | the most points kept, the nearest |
| `PointsOptions::min_views` | `2` | `track_min_views` | the fewest observations a point needs |
| `PointsOptions::max_reproj_px` | `2.0` | `max_reproj_px` | the largest error any observation may have |
| `ClusterTracksOptions::radius_px` | `48.0` | `cluster_radius_px` | how far from the pixel a cluster's member may be |
| `ClusterTracksOptions::max_clusters` | `16` | `cluster_max` | the most clusters tried, the nearest |
| `ClusterTracksOptions::max_reproj_px` | `2.0` | `max_reproj_px` | the largest error any member may have |
| `ClusterTracksOptions::members` | `Any` | `cluster_members` | which members may be used, `Any` or `Kept` |
| `GuidedOptions::radius_px` | `24.0` | `guided_radius_px` | how far from the pixel a queried keypoint may be |
| `GuidedOptions::max_keypoints` | `8` | `guided_max` | the most keypoints matched, the nearest |
| `GuidedOptions::skip_px` | `-1.0` | `guided_skip_px` | keypoints this near the pixel or nearer are skipped |
| `GuidedOptions::epipolar_px` | `2.0` | `guided_epipolar_px` | how close a candidate's ray must pass, in px |
| `GuidedOptions::ratio` | `0.8` | `guided_ratio` | the nearest descriptor over the second nearest, at most |
| `GuidedOptions::max_distance` | `250.0` | `guided_max_dist` | the largest descriptor distance of a match |
| `GuidedOptions::loose_distance` | `400.0` | `guided_loose_dist` | the largest of a match added after the triangulation |
| `GuidedOptions::min_views` | `2` | `guided_min_views` | the fewest sightings a candidate needs |
| `GuidedOptions::max_reproj_px` | `2.0` | `max_reproj_px` | the largest error any sighting may have |
| `ConstellationSeedOptions::target` | `50` | `constellation_target` | the constellation's radius holds about this many keypoints |
| `ConstellationSeedOptions::min_inliers` | `6` | `constellation_min_inliers` | the fewest agreeing correspondences an image needs |
| `ConstellationSeedOptions::seed_radius_px` | `6.0` | `constellation_radius_px` | the seeded cluster's radius; the query reads only its position |
| `ConstellationSeedOptions::max_reproj_px` | `3.0` | `constellation_max_reproj_px` | the largest error any carried position may have |
| `ConstellationSeedOptions::at` | `Pixel` | `constellation_at` | where the queries are made from, `Pixel` or `Keypoints` |
| `ConstellationSeedOptions::lateral_max` | `4` | `lateral_max` | the most keypoints queried from |
| `ConstellationSeedOptions::lateral_radius_px` | `24.0` | `lateral_radius_px` | how far from the pixel those keypoints may be |

## Python bindings

```python
from sfmtool import bench

anchors = bench.nearby_points(edited, images, image, (x, y),
                              options={"radius_px": 40.0, "max_points": 8})

sources = bench.NearbyTrackSources(edited, forest=LazyKdForest(kdf),
                                   matches=MatchesFile(path),
                                   sift=[...])  # one .sift path per image
anchors += bench.nearby_cluster_tracks(edited, images, sources, image, (x, y),
                                       options={"members": "any"})
anchors += bench.guided_matches(edited, images, sources, image, (x, y))
anchors += bench.constellation_seeds(edited, images, sources, image, (x, y),
                                     options={"at": "pixel"})
```

`NearbyTrackSources` holds the inputs the sources read beside the
reconstruction, each optional and built once per capture: `forest`, the SIFT
index as a `LazyKdForest`, its images matched to the reconstruction's by name;
`matches`, a cluster-patches `MatchesFile`, indexed onto the reconstruction's images by name;
`keypoints`, one `(positions, affine_shapes)` pair of float32 arrays per image
as `TrackAtPixelSources` takes them; and `sift`, one `.sift` path per image,
read with `read_sift_files`, whose descriptors are kept, and whose keypoints
are kept too when `keypoints` is left out. Its keyword `progress`, a
`sfmtool.progress.Progress` (default `None`), receives the count of `.sift`
files read, as `image`, and stops the reads when cancelled, which raises
`InterruptedError`. A source whose input it does not hold returns an empty
list. `images` is a list of decoded images or an `ImagePyramidSet`, as every
bench step takes them. `options` overrides fields by their Rust names; an
unknown key is a `ValueError`, as is an image or pixel that names no place.
Each source
takes `progress`, a `sfmtool.progress.Progress` (default `None`), that it runs
under as the Rust source does (§ "Rust API"); cancelling it raises
`InterruptedError`. Each candidate
comes back as the harness's anchor dict: `source` (the harness's names,
`"tracks"` for the points, `"clusters"`, `"guided"` and `"constellation"`),
`id`, `position` and `w` (`0` for a bearing), `views` (`[image, x, y]` rows,
the queried image first), `query_pixel`, `distance_px`, `n_views`,
`max_reproj_px`, `max_ray_angle_deg` and `depth`.

## Testing

[`bench/nearby/source_tests.rs`](../../../crates/sfmtool-core/src/bench/nearby/source_tests.rs)
decides the sources on the bench's synthetic capture, a grid of points on a
textured plane seen by three cameras, with the middle point deleted and the
query made at its pixel: the eight grid neighbours are found nearest first,
without the deleted point, with the queried sighting first and a range that
holds their distance, and a queried image that is not a view refused by
`ray_distance` and `range` alike; a point one photograph puts 3 px away is left out until
the bar allows it; a point with too few observations is left out; a point at
infinity is found as a bearing, at its unit direction with infinite depth and
distance and no ray angle; and a query
that names no place is refused. On the same plane seen by four cameras, a
cluster with one member 8 px off keeps the other three, and all four once the
bar allows the error; a cluster whose worst member is the queried one gives
nothing; the member policy decides between a kept and a rejected member in
one image; and sightings meet where their rays do, the off one carrying the
largest error. Guided matching, on keypoints placed at the projections of
plane points with their own descriptors, finds the match along the ray in two
images and the loose one in a third after them; a keypoint on the queried ray
further out whose descriptor is nearly as close makes that image's match
ambiguous, and it is refused until the ratio allows it; and descriptors that
are not row for row with the keypoints are refused, as are bytes that are not
whole descriptor rows. `read_sift_files`, on files with different numbers of
features, gives both columns row for row and counts each file; a missing file
is refused by its path; and a cancel after the second file stops it before it
opens the third. The constellation, over a
`.kdf` written for thirty plane points seen by every camera, carries the pixel
to where the point projects in each other image and meets at the point, adds
one candidate per keypoint queried from with `Keypoints`, and finds nothing
under a bar no image reaches or from a radius that holds no keypoint; a seed
radius of zero, and an index file cut short after it was opened, are refused
with `ConstellationQuery`. A cancelled progress stops every source with
`Cancelled`; guided matching counts the three other images and, cancelled at
its first count, matches no other; the constellation stops when cancelled as
the index search opens its phase; and `find_nearby_tracks` reports guided
matching's count inside the `guided` phase it opened.
[`tests/rust_bindings/bench/test_nearby_sources_rust_bindings.py`](../../../tests/rust_bindings/bench/test_nearby_sources_rust_bindings.py)
checks the bindings on the seoul_bull fixture with its longest track held out,
and that each runs under the `progress` it is given and raises
`InterruptedError` when it is cancelled.
Parity with the harness's Python is measured by running the harness with
`sources_impl=rust` and `sources_impl=python`.
