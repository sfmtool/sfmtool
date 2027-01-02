# Edit Specifications

One spec per **edit family** of the SfM Explorer: the operations that give a
loaded reconstruction a new version. Each is a small spec in the shape of
[`resect-image.md`](resect-image.md) -- invocation, the mechanism it wraps,
what the version's label says, testing, non-goals -- because the shared part is
elsewhere: the value and its overlay are
[`../../core/reconstruction/edited-reconstruction.md`](../../core/reconstruction/edited-reconstruction.md),
the version list and its cursor are [`../document-model.md`](../document-model.md)
and [`../edit-history.md`](../edit-history.md), and the write is
[`../saving.md`](../saving.md).

Every family's mechanism is a **pure function in `sfmtool-core`**, bound through
`sfmtool-py` so the same edit is available offline; what a spec here adds is the
invocation, the version's label and the history entry.

| Document | Description |
|----------|-------------|
| [add-image-to-tracks.md](add-image-to-tracks.md) | Add one image's observations of the points it sees and does not observe, from the image menu below Resect Image, on the background worker, as the node's next version with nothing else moved. |
| [add-images.md](add-images.md) | Add photographs of the workspace to a reconstruction as images without poses, from the reconstruction row's context menu, behind a dialog that lists the ones in its image directories with the camera each would be read through, on the background worker, as the node's next version with no index moved; and how the viewer shows an image with no pose. |
| [sort-images.md](sort-images.md) | Put a reconstruction's images in the image name order, from the reconstruction row's context menu under Add Images, on the GUI thread, as the node's next version with the bench, the image selection and camera view following their photographs and no point moved. |
| [calibrate-colour-model.md](calibrate-colour-model.md) | Calibrate a reconstruction's colour model, jointly or only its images that are not calibrated, from the reconstruction row's context menu under Drop Patch Surfaces, each behind a dialog of the settings of its op, on the background worker, as the node's next version with nothing moved; the joint calibration's label carries the images calibrated and the held-out leftover, and the Drop Colour Model entry's hover text, the Image Browser's tooltip and the wire say what the model holds. |
| [drop-colour-model.md](drop-colour-model.md) | Reset a reconstruction's colour model to the identity model, from the reconstruction row's context menu under the two calibrations, on the background worker, as the node's next version, greyed on a node that holds the identity model. |
| [clear-inconsistent-colour.md](clear-inconsistent-colour.md) | Judge every view of a reconstruction by colour through its colour model and retire the views that differ from their point's other views over too much of their patch, from the reconstruction row's context menu under Drop Colour Model, on the background worker, as the node's next version; greyed on a model that calibrates no image, and its label counts the views retired. |
| [bundle-adjust.md](bundle-adjust.md) | Refine every pose and every point of the selected reconstruction against its observations, from the Edit menu, with every camera's focal held or released. |
| [eraser-brush.md](eraser-brush.md) | Delete the visible points of the selected reconstruction that a brush stroke in the 3D viewport passes over, chosen on the viewport's tool strip, previewed under the circle before the press and deleted on release as one version. |
| [move-camera.md](move-camera.md) | Move one image's pose by hand: camera view with the camera coming along, so every navigation input moves it, with a live residual readout and one version when the lock is released. |
| [bake-transform.md](bake-transform.md) | Write a reconstruction's display transform into its points, poses and bench, from the reconstruction row's context menu, and return it to its own frame as one version, the picture holding still. |
| [scale-to-median-measurement.md](scale-to-median-measurement.md) | Scale a reconstruction to a physical unit by the median of the factors its stored distance measurements imply, from the reconstruction row's context menu under Bake Transform, behind a dialog that shows how well the measurements agree, as one version that declares the unit, the 3D view left where it is. |
| [commit-track.md](commit-track.md) | Write the focused bench track into the reconstruction: the one step of the bench that touches the file, replacing the point it came from or creating one, with the bench and the value stated in one version. |
| [fill-surface-gaps.md](fill-surface-gaps.md) | Add a measured patch between each pair of neighbouring patch surfaces that look like one surface and overlap little, from the reconstruction row's context menu under Refine All Normals, behind a dialog of the settings of the op Fill Surface Gaps, on the background worker, as the node's next version with nothing moved or removed; the run's report stays with the version, and lists the added points by how they agree with their neighbours, worst first. |
| [expand-all-track-views.md](expand-all-track-views.md) | Add to every point of a reconstruction an observation in each image that sees its patch and that its track's thresholds take in, as Track View's *Geometry Search*, descriptor search and *Commit* do for one track with every observation kept, from the reconstruction row's context menu under Fill Surface Gaps, behind a dialog of the settings of the op Expand All Track Views, on the background worker, as the node's next version with no observation removed and nothing moved. |
| [prune-covered-observations.md](prune-covered-observations.md) | Retire every observation a finer tracked one covers in the same photograph, and drop the points left with too few, from the reconstruction row's context menu, behind a dialog of its settings, with nothing re-solved. |
| [build-patch-cover.md](build-patch-cover.md) | Replace every point of a reconstruction with a patch cover, a few patches, each as large as the photographs agree on one surface, that together cover what they can of the photographs, from the reconstruction row's context menu under Prune Covered Observations, behind a dialog of the settings of the op Build Patch Cover, on the background worker, as the node's next version with the same cameras and images, whose undo brings the points back. |
| [refine-all-normals.md](refine-all-normals.md) | Turn every finite point's patch to its grown-plane normal and commit it, as Track View's *Grown Plane Normal* and *Commit* do for one track with every observation kept, from the reconstruction row's context menu under Refit All Points, on the background worker, as the node's next version with no camera and no point's centre moved and points at infinity skipped. |
| [refit-all-points.md](refit-all-points.md) | Fit every point of a reconstruction to the render of its reference observation and commit it, as Track View's *Fit* and *Commit* do for one track with every observation kept, from the reconstruction row's context menu, on the background worker, as the node's next version with no camera moved. |
| [resect-image.md](resect-image.md) | Re-estimate one image's pose against structure held out from it, from the tracks and the clusters of the workspace's cluster patches of its images, from the image menu, on the background worker, which builds the cluster patches where the workspace has none, and keep the answer as the node's next version. |
| [switch-camera-model.md](switch-camera-model.md) | Switch one camera to a model fitted to it, or refit a spline camera to another coefficient count or domain end, shown first as a proposal from the Camera Intrinsics panel's `Switch Model…`, with the observation comparison and a preview of the retriangulation in the 3D view, and applied with the camera's tracks retriangulated, as one version; MCP `switch_camera_model` also makes the lens-only switch directly. |
| [retriangulate-point.md](retriangulate-point.md) | Re-solve structure at the poses and the lenses the value already holds: one point from its context menu in the 3D viewport, or every point from the reconstruction row's, by every observation or by the consensus fit, which keeps every observation and selects one that disagrees, as the node's next version. |

The two edits that predate this directory are specced with the document model
they were built to exercise: **delete point** (the point edit) and **delete
image** (the bulk edit), in
[`../document-model.md`](../document-model.md) § "Two kinds of edit".
