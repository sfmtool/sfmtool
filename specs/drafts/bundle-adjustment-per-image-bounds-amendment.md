# What reads the images at a bound in bundle adjustment (amendment)

**Status:** Draft

Amends [`../core/geometry/bundle-adjustment.md`](../core/geometry/bundle-adjustment.md)
§ "The bounds on the per-image adjustments". Bundle adjustment keeps each
image's intrinsic adjustment (its focal scale, principal-point offset, radial
correction and rolling-shutter rates) inside a fixed interval, one for every
camera of a solve, and reports the images that end at a bound. This draft holds
the parts that are not built: what the report's readers do with it, and bounds
a caller chooses per camera or outside Python and Rust.

## Open questions

- **What reads the report.** An image at a bound is evidence of a misplaced
  pose. `BundleAdjustment::images_at_bound` and the reconstruction-level
  report's `at_bound` carry it to Rust and Python callers, and nothing else
  reads it: the viewer's Action Log line, the MCP `bundle_adjust` reply and
  `sfm xform --bundle-adjust`'s summary name the images beyond two prior widths
  and not those at a bound. They could name both, the viewer could select the
  images at a bound after an adjustment, and the inclusion passes could class
  such an image with the stuck images, which are resected. The last waits on
  the wider work on groups of images that are consistent among themselves and
  misaligned with the rest, where a group is moved by one transform and not one
  image at a time.
- **Where a stuck image at a bound is resected from.** The passes resect a
  stuck image through its intrinsics as they stand, its adjustment at the bound
  included. For an image that a wrong pose drove there, its camera's shared
  values are the better guess, and a resection could start from those. In
  [the measurements](../core/geometry/bundle-adjustment-measurements.md#the-bounds-on-the-per-image-adjustments)
  two images end stuck at a bound that way.
- **The mean of a group at a bound.** An image at a bound counts in the mean
  its camera takes after a round, which one image of `n` moves by at most a
  bound over `n`. A group of misplaced images at one bound would move it by the
  group's share of the bound. Leaving images at a bound out of the re-centring
  alone would make its mean differ from the mean the prior and the mean hold
  are about, so the three would change together. That is worth it only if a
  capture shows a group moving the shared value.
- **Per-camera bounds.** A lens without autofocus or stabilisation moves by
  nothing, and a caller who knows that could set a tighter interval per camera,
  on `CameraRelease` or as a list beside it. The derived width already holds
  such a camera's images close, so this is left out until a case needs it. The
  rolling-shutter rates' bound could likewise follow from the frame's readout
  time where that is known, since the rate is the turning rate times that time.
- **The bounds on the other surfaces.** The viewer's dialog, the MCP
  `bundle_adjust` tool's `image_prior` and `sfm xform` run at the default
  bounds and take no others. Whether any of them should take the bounds waits
  on a case that needs them changed.
