# Candidate track spawning: localize new tracks at patch-frame offsets

## Overview

Candidate track spawning proposes new reconstructed points beside existing
ones and checks each proposal against the photographs. A reconstructed point
here carries a patch: a small flat square of surface with a centre, an
orientation and a size. The caller names such a point and an offset within
its patch's plane. The function places a copy of the patch at that offset,
searches for it in the images the caller lists, and triangulates a 3D
position from the pixels where it was found. It then applies the tests a real
track's observations must pass (a track being a point together with the pixel
where each image sees it). For each request it returns the new position, the
images the copy was found in and its pixel in each, or the test that rejected
it. It is a way to add points on surface that existing points sit next to but
do not cover. It is offered to Python as
`sfmtool.patches.spawn_candidate_tracks`; no pipeline in this repository calls
it, and its tests and binding exercise it.

The function chooses no offsets and assembles no tracks: it turns a batch of
(parent, offset) requests into vetted `(position, views, keypoints)` results,
and the caller decides where to ask and what to do with the survivors.

A candidate that fails any gate is reported with the stage that killed it,
not silently dropped: callers budget and diagnose on those counts.

## Candidate construction

Per request `(parent p, du, dv)`:

- Center `X_c = X_p + du · hu_p + dv · hv_p` — offsets are in units of the
  parent's half-extent vectors, so a request speaks the patch's own scale
  and stays in its plane.
- Frame: the parent's `(hu, hv)` translated to `X_c` (same orientation and
  extents — the candidate hypothesizes locally planar surface).
- Patch views: per candidate, the images in which the pipeline will *attempt*
  to find it — its whole search scope. Localization can only drop views
  from this set, never add any, so it is the ceiling on the spawned
  track's observations and the baseline `too_few_views` is judged
  against. It is caller-supplied because deciding which images plausibly
  see a hypothetical 3D spot is visibility knowledge the kernel does not
  have. A candidate one patch diameter from its parent is imaged by
  essentially the same cameras, so the parent's views suit it; views for a
  candidate over an image region no observation claims can come from
  frustum or [coverage](../analysis/observation-coverage.md) queries. The
  set should stay tight: the reference-view rule picks the candidate's
  reference from every view in it, and every view in it is rendered and
  searched, so a view that never sees the spot costs time and can be the
  one the rule picks.

Candidates are finite: the offsets displace the frame in scene units and the
output is a triangulated position, neither of which a point at infinity has, so
an infinity parent is rejected rather than gated.

## Pipeline

All candidates go through the existing batch kernels as **one** batch each
(one patch cloud of all candidates, one localization call, one sub-pixel
refinement call, one triangulation call — the composition adds no
parallelism of its own):

1. **Discrete localization** over each candidate's views, seeded at the
   view's projection of `X_c`, with the kernel's `search` /
   `max_shift_px` semantics. Views the localizer rejects are gone. A
   candidate has no stored reference, so the [reference-view
   rule](reference-view.md) picks one from the views' renders at their
   seeds, and every other view is aligned to that render in one pass (where
   the rule finds no eligible view, nothing is aligned and every view keeps
   its seed; [patch-keypoint-localization.md](patch-keypoint-localization.md)).
2. **Sub-pixel refinement** (`refine_subpixel`; `false` skips) seeded at the
   localized keypoints, against the reference the localizer aligned them to.
3. **Triangulation** from the refined keypoints' camera rays.
4. **Gates**, in order, each recording its casualty:
   - `too_few_views` — fewer than `min_views` views survived localization.
     A candidate below the floor is not refined or triangulated at all.
   - `bad_triangulation` — non-finite triangulation, a degenerate solve
     (unobservable depth, so the reported point is a minimum-norm artifact
     rather than an intersection), or a point that is not in front of every
     surviving camera.
   - `high_reproj` — RMS reprojection error of the triangulated position
     against the refined keypoints exceeds `max_reproj_rms_px`. If the
     position does not project into one of the surviving views at all
     (behind that camera, or outside its model's domain), the RMS is
     infinite, so the candidate is reported as `high_reproj` rather than
     `bad_triangulation`.

Survivors report status `spawned`. Results are deterministic: the
underlying kernels are deterministic and candidates are independent.

## API

The primitive lives in
[spawn.rs](../../../crates/sfmtool-core/src/patch/spawn.rs), bound as
`sfmtool.patches.spawn_candidate_tracks`.

```rust
pub struct SpawnParams {
    pub resolution: u32,          // sampling grid, as in localization (24)
    pub search: f64,              // localizer search half-width, grid px (6.0)
    pub max_shift_px: f64,        // localizer shift gate, image px (8.0)
    pub refine_subpixel: bool,    // run the sub-pixel refinement (true)
    pub min_views: u32,           // surviving-view floor (3)
    pub max_reproj_rms_px: f64,   // acceptance gate, image px (2.0)
}

pub fn spawn_candidate_tracks(
    views: &[ProjectedImage<'_>],     // camera + pose + photograph per image
    pool: &RegionPool,                // the caller's, for this call
    cloud: &PatchCloud,               // the parents
    parents: &[u32],                  // per candidate; may repeat
    offsets_uv: &[[f64; 2]],          // per candidate (du, dv)
    patch_views: &[Vec<u32>],         // per candidate
    params: &SpawnParams,
    progress: &Progress<'_>,          // its cancel flag reaches the reads; nothing is reported
) -> Result<SpawnedTracks, SpawnError>
```

`SpawnedTracks`, parallel over candidates with CSR observations:

- `status` — u8: 0 `spawned`, 1 `too_few_views`, 2 `bad_triangulation`,
  3 `high_reproj`.
- `positions` — `(n, 3)` f64, the triangulated position (`NaN` rows for
  non-`spawned`).
- `requested_centers` — `(n, 3)` f64, `X_c` (always filled; lets callers
  measure displacement).
- `reproj_rms_px`, `n_views` — per candidate. `reproj_rms_px` is `NaN` for a
  candidate that died before the reprojection stage; `n_views` counts the views
  actually carried into triangulation, so it is `0` for a candidate the view
  floor stopped.
- `obs_offsets` (`n + 1`), `obs_view_indexes`, `obs_keypoints_xy`
  (`(n_obs, 2)` f64) — the surviving observations of every candidate that
  reached triangulation, in view-index order.

Before spawning anything, the call checks the batch and returns a `SpawnError`
for an `offsets_uv` or `patch_views` whose length differs from `parents`
(`OffsetsLength`, `PatchViewsLength`), a parent index out of range for the
cloud (`ParentOutOfRange`), a parent at infinity (`ParentAtInfinity`), a
patch view out of range for `views` (`ViewOutOfRange`), and a candidate whose
patch views' photographs differ in channel count, as a grey and a colour
photograph do (`ChannelCounts`), since the localization and the refinement
compare a candidate's views with each other. `check_spawn_requests` runs the
same checks alone but the last, which needs the photographs, so the binding
refuses a malformed batch before it builds the image pyramids. The localization and the refinement read the
photographs through `pool`, and a read that fails is
`SpawnError::Photograph`, with nothing spawned. A `search` whose localizer
buffers cannot be allocated is `SpawnError::OutOfMemory`, with the bytes asked
for, rather than an abort.

The Python binding (`views, images, cloud, parents, offsets_uv, patch_views`,
then the keyword params and `progress=None`)
takes the existing `CameraViews` / `ImagePyramidSet` / `PatchCloud` objects —
or, like its sibling patch kernels, a reconstruction and a list of images —
plus numpy arrays (`patch_views` as a list of sequences), keyword params with the
defaults above, and returns the result arrays as a dict keyed as above. It
raises `ValueError` for an `offsets_uv` that is not `(n, 2)` and for each
refusal of `SpawnError`, with the error's message, and `RuntimeError` for
`SpawnError::Photograph`, which a photograph in memory never gives; its
message names the photograph, or says it is one in memory and carries the
read's message. Its `progress`, a `sfmtool.progress.Progress`, is the core
call's: cancelling it stops the call with `InterruptedError`, and nothing is
reported through it. The call runs on a thread of its own, so Ctrl+C stops it
with or without a `progress`
([python-bindings.md § "Signal handlers during a run"](../../python-bindings.md#signal-handlers-during-a-run)).

### Seeding localization with `patch_keypoints`

`spawn_candidate_tracks` itself seeds localization at each view's
projection of `X_c`, and seeds sub-pixel refinement at the localized
keypoints. The localization kernels also accept explicit per-view seeds,
for callers that have better seeds than a projection. The single-point
kernels take them as `Option<&[Option<[f64; 2]>]>`, parallel to the point's
patch views, where a `None` entry seeds that view at the point's own
projection. The batch entry `localize_patch_cloud_keypoints` (in
[keypoint_localize.rs](../../../crates/sfmtool-core/src/patch/keypoint_localize.rs))
takes one such list per patch, and an empty list seeds every view of that
patch at its projection.

The Python binding `PatchCloud.localize_keypoints` exposes these seeds as the
optional `patch_keypoints` parameter: a dict `point_index -> [[x, y] |
None, ...]` in source-image pixels, one entry per patch view of that point,
in order. A `None` entry seeds that view at the projection while the
other views keep their explicit seeds. A point absent from the dict, and
every point when the parameter is `None` (the default), is seeded at its
projection in every view. `refine_keypoints` takes `patch_keypoints` in the
same shape, `None` entries included; there a point absent from the dict
takes its seeds from the reconstruction. The binding raises
`ValueError` for a seed list whose length differs from the point's patch views,
for a point that is not in the cloud, and for a point that `point_indexes`
excludes.

Seeding at a point's stored observations rather than at its projection lets
a caller localize a point whose 3D position is wrong: both the search
window and the `max_shift_px` gate are then centred on the observations the
caller trusts. A `None` entry serves a point whose patch views mix observed
views with expansion candidates: a candidate view has no observation, and so
no keypoint, and takes the projection while the observed views keep theirs.

## Testing

Sibling tests under `patch/spawn/` following the patch kernels' synthetic-
image test idiom: a textured plane seen by several cameras, where a
candidate offset inside the textured region localizes, refines,
triangulates onto the plane (status `spawned`, position on the plane
within tolerance, `n_views` full); a candidate pushed off every image
(`too_few_views`); a `min_views` floor just above the surviving count
(`too_few_views`); an unreachable `max_reproj_rms_px` (`high_reproj`);
`refine_subpixel = false` still spawning (discrete-only); multiple candidates
per parent in one batch matching the same candidates spawned separately
(batch independence); and CSR bookkeeping (offsets sum to observation
count, view-index ordering). Binding tests exercise the dict surface, the
dtype acceptance, `ValueError` on malformed inputs, and the
`patch_keypoints` parameter of `localize_keypoints` (explicit seeds at
the true keypoints reproduce the default behaviour when the projection is
already correct, and recover a point whose cloud position is displaced
while its seeds point at the true image locations — the case the default
projection seeding cannot recover).
