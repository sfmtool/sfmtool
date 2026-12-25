# Findings: fix-1220-52-kdf-query-limits

Findings made while limiting `query_workers` and the constellation query's
`iterations`, on branch `fix-1220-52-kdf-query-limits`, outside that change. The
one below was found by comparing the spec's list with a search for
`Watch::Polled`.

## Spec

**Complete the list of bindings that pass `Watch::Polled`**
- Location: [`specs/python-progress.md`](../specs/python-progress.md) § "How a binding takes it", the paragraph beginning "The bindings that pass `Watch::Polled` are".
- Problem: the paragraph lists the bindings that pass `Watch::Polled` and ends with "Every other binding passes `Watch::AtEvents`", but these pass `Watch::Polled` and are not in it: `KdForest`'s constructor and `query`, `LazyKdForest`'s `query` and `query_with_stats`, `background_floor_clusters`, `verify_kdf`, `align_by_points`, `NearbyTrackSources` when it is given `.sift` files, `fill_surface_gaps`, `add_images`, `clear_inconsistent_colour`, `resect_stuck_images`, `bundle_adjust_in_passes`, `refine_image_poses`, `bundle_adjust_image_subset` and `bundle_adjust_point_subset`. A reader takes from it that Ctrl+C waits for these calls' next event, which it does not. [`specs/python-bindings.md`](../specs/python-bindings.md) § "Signal handlers during a run" holds a second list of the same bindings, which has some of these and not others.
- Proposed fix: keep one list, in `python-bindings.md`, complete it, and replace the paragraph in `python-progress.md` with the rule for choosing and a link to that list.
- Effort: small.
- Risk: low, text only.
