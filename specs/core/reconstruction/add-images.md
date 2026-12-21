# Adding images to a reconstruction

A reconstruction holds the photographs it was solved from, but a workspace
often has more: frames a solve left out, or photographs taken later of the same
place. Adding an image puts one of those photographs into the reconstruction
without a pose. It is read through a camera the reconstruction already has, it
observes no point yet, and it carries every per-image value a `.sfmr` file
stores for an image, computed from the photograph. Posing it is a separate,
later step.

Two functions do this. `choose_camera` says which of the reconstruction's
cameras a new photograph is read through: a camera of the photograph's size,
and among those the camera of the image nearest it in its sequence of numbered
files. `add_images` appends the images. The viewer calls the first to fill its
dialog and the second with the cameras chosen there, and pushes the result as
a version of the node, as it does every edit that returns a whole value
([edited-reconstruction.md](edited-reconstruction.md),
[../../gui/document-model.md](../../gui/document-model.md)). The viewer's
*Add Images* entry and its dialog are specified in
[../../gui/edits/add-images.md](../../gui/edits/add-images.md).

## Rust API

Both live in
[add_images.rs](../../../crates/sfmtool-core/src/reconstruction/add_images.rs),
as `sfmtool_core::reconstruction::add_images`.

```rust
pub fn choose_camera(image_set: &ImageSet, name: &str, width: u32, height: u32) -> CameraChoice;

pub enum CameraChoice {
    Sequence { camera: u32, image: usize }, // the nearest sequence image's camera
    OnlyCameraOfSize { camera: u32 },       // no sequence image fits; one camera does
    Ambiguous { cameras: Vec<u32> },        // no sequence image fits; several cameras do
    NoCameraOfSize,
}
impl CameraChoice { pub fn camera(&self) -> Option<u32>; }

pub struct ImageToAdd {
    pub name: String,        // an image name, relative to the workspace directory
    pub camera: Option<u32>, // None: the camera choose_camera chooses
}

pub fn add_images(
    recon: &SfmrReconstruction,
    images: &[ImageToAdd],
    progress: &Progress<'_>,
) -> Result<SfmrReconstruction, AddImagesError>;

pub enum AddImagesError {
    Rig,
    SiftFiles,
    NoWorkspace,
    InvalidName { name: String, reason: String },
    AlreadyPresent { name: String },
    Repeated { name: String },
    Photograph { name: String, path: PathBuf, reason: String },
    UnknownCamera { name: String, camera: u32, count: usize },
    CameraSize { name: String, camera: u32, camera_size: (u32, u32), photograph_size: (u32, u32) },
    AmbiguousCamera { name: String, cameras: Vec<u32> },
    NoCameraOfSize { name: String, photograph_size: (u32, u32) },
    ColourModel { reason: String },
    Cancelled,
}
```

The sequence rule reads names through `image_name_parts` in
`sfmtool-archive-io`, the split the image name order compares by
([../../formats/archive-io-crate.md § Image name
order](../../formats/archive-io-crate.md#image-name-order)), so a sequence and
the order agree on which digits are a file's number.

### Why it is shaped this way

**The camera choice is its own function.** The viewer's dialog shows the
camera each photograph will get before anything is added, and asks only where
the rule cannot choose. A choice made inside the edit could not be shown
first. `choose_camera` takes the photograph's size rather than reading it, so
it decodes nothing and a caller that lists many photographs reads each header
once, with `camera::image::image_dimensions` on the workspace directory joined
with the name, as `add_images` does.

**A camera given or not, per image.** `ImageToAdd::camera` is the dialog's
answer where it asked, and `None` elsewhere lets the edit apply the rule
itself, so a caller with nothing to ask, such as an MCP tool given names only,
calls the edit alone.

**One refusal refuses the call.** The images of one call become one version,
which a person undoes as one step. A call that added the images it could and
dropped the others would push a version that is not what was asked for, and
the caller would have to read a report to find out which were left out. Every
refusal but a photograph whose pixels do not decode, or decode to another size
than its header states, is found before any photograph is decoded, from the
names, the cameras and each photograph's header, so such a refused call costs
a header read per image. The error names the image and says what is wrong with it.

**An error enum, not a string**, so that the viewer can tell a choice the
person has to make (`AmbiguousCamera`) from an input that cannot be added.

**No report.** What the edit did is in the value: the new images are the last
ones, each with its camera.

### Example

```rust
use sfmtool_core::camera::image::image_dimensions;
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::add_images::{add_images, choose_camera, ImageToAdd};

let name = "frames/frame_0042.jpg";
let (width, height) = image_dimensions(&recon.workspace_dir.join(name))?;
let camera = choose_camera(&recon.image_set, name, width, height).camera(); // None: ask
let added = add_images(
    &recon,
    &[ImageToAdd { name: name.into(), camera }],
    &Progress::none(),
)?;
assert!(!added.image_set.images.last().unwrap().is_posed());
```

### Python binding

`add_images` is bound as `SfmrReconstruction.add_images`
([add_images.rs](../../../crates/sfmtool-py/src/reconstruction/add_images.rs)),
so the edit the viewer runs is available offline:

```python
added = recon.add_images(["frames/frame_0042.jpg"], cameras=None, progress=None)
```

`image_names` are the image names to append, in order. `cameras` is `None`,
for the camera the rule chooses for every image, or a list as long as
`image_names` whose entries are a camera index or `None` for the rule, as
`ImageToAdd::camera` is. It returns a new `SfmrReconstruction` and leaves this
one as it was. A refusal raises `ValueError` with the error's message, a
photograph that is missing or cannot be read or decoded (`Photograph`)
`OSError`, and a cancel through `progress` `InterruptedError`.
`choose_camera` is not bound.

## The camera rule

A camera is a **candidate** for a photograph when its width and height equal
the photograph's, in stored pixel order, the order every reader of a
photograph decodes it in: a camera's intrinsics are in pixels, so a camera of
another size cannot read it.

The photograph's **sequence** is the images of the reconstruction whose name
has the same prefix and the same suffix as its name, where the prefix is the
text before the file number, the directories included, and the suffix the text
after it ([the file number](../../formats/archive-io-crate.md#image-name-order)).
So `walk/frame_0042.jpg` is in the sequence of `walk/frame_0001.jpg`, and not
of `walk/frame_0001.png` or `run/frame_0001.jpg`. A name with no file number
has no sequence.

1. **Among the images of the sequence whose camera is a candidate**, the one
   whose file number is nearest the photograph's gives its camera
   (`Sequence`). Of two equally near, one before and one after, the one before
   wins: a capture extended by later frames takes the camera of the frame each
   follows. Of two with the same number, such as `f_01.jpg` and `f_1.jpg`, the
   first in the image name order wins. Numbers compare as `u128`; a file number
   too large for one is compared with no other, so its image is outside every
   sequence.
2. **When no image of the sequence has a candidate camera**, the one candidate
   camera of the reconstruction is chosen (`OnlyCameraOfSize`). With several,
   the choice is the caller's (`Ambiguous`, listing them); with none, the
   photograph cannot be added (`NoCameraOfSize`), since no new camera is
   fitted here.

A sequence image whose camera is of another size is passed over rather than
refusing the photograph, so a capture that changed resolution part way takes a
camera that can read it. The choice is made against the images the
reconstruction holds, not the others being added in the same call.

A camera the caller names overrides the rule, and must still be a candidate.

## What a new image holds

`add_images` appends the images after the existing ones, in the order given,
so every existing image keeps its index and nothing that names an image by
index changes (`sort_images_by_name` then puts them in the image name order,
[sort-images.md](sort-images.md)): the tracks, the point constraints' reference images and the
measurements are carried over as they are, with every point and observation.
Each per-image column grows by one row per new image, holding:

| Column | A new image's row |
|--------|-------------------|
| `names`, `camera_indexes` | its name and its camera |
| `quaternions_wxyz`, `translations_xyz` | NaN in every component: no pose (`SfmrImage::is_posed` is false) |
| the per-image intrinsic adjustments | zero, so it is read through its camera exactly; each adjustment column the file holds gets a zero row |
| `sharpness`, `gradient_structure_tensors_xx_yy_xy` | computed from the photograph through the reconstruction's `image_to_gray` |
| `image_file_hashes` | the XXH128 of the photograph's bytes |
| `thumbnails_y_x_rgb`, when the reconstruction has it | the photograph resized to 128 x 128 by `thumbnail_from_rgb`, the resize a `.sift` thumbnail is made with |
| `derived/depth_statistics` | a count of zero, an infinity count of zero, no depths, as for an image that observes nothing |
| `derived/observed_depth_histogram_counts` | zeros |

A value that records no `image_to_gray`, as one a solve or an import built,
holds no readings for any image, so a new image gets none either, and a save
gathers them all ([sfmr-file-format.md § Where a writer gets the
values](../../formats/sfmr-file-format.md#where-a-writer-gets-the-values)); it
can verify a new image's photograph by the hash this edit stored. The result
carries no content hash, since it is no longer the file its input was read
from, and the derived per-image maps are rebuilt for the new image count. An
empty `images` returns the input unchanged, with its content hash.

Each photograph is read once: its bytes are hashed, and one decode of them
gives its readings and its thumbnail. The decodes run on the rayon pool, at
most as many at once as fit in half of physical memory, by the rule
`SfmrReconstruction::gather_image_readings` uses, and `progress` counts the
photographs and is checked for a cancel before each, so the call can take
longer than a second for many large photographs and still be stopped.

## Refusals

The call is refused, adding nothing, when:

- the reconstruction groups its images into **rig frames** (`Rig`): a new rig
  frame needs an image of every sensor, which one call adding single images
  does not describe;
- its observations are **`.sift` feature indexes** (`SiftFiles`): its
  `feature_tool_hashes` and `sift_content_hashes` name each image's `.sift`
  file, and a new image has none yet. *Build SIFT Files* builds the files of
  the images a node holds, so it cannot make one for an image before it is
  added, and an image added with no hashes could not be saved. The message
  suggests converting the reconstruction to embedded patches first;
- it has **no workspace directory** to find photographs in (`NoWorkspace`);
- its **colour model** holds a calibrated image or a camera's curve and is
  not one record per image and one curve per camera (`ColourModel`), so
  its records cannot be carried to the result. No operation makes such a
  value: it is one whose `ImageSet::images` or `ImageSet::cameras` a
  caller changed in place. An added image is not calibrated, and every
  other image keeps its colour record
  ([colour-model.md § The operations](colour-model.md#the-operations));

and, for the first image in the order given that breaks a rule, when its name
is **not an image name** (`InvalidName`, by `validate_image_name`), is
**already an image** of the reconstruction (`AlreadyPresent`) or is **given
twice** (`Repeated`); its **photograph** is missing, cannot be read or cannot
be decoded, or decodes to a size its header does not state (`Photograph`); the
camera it names is **past the cameras** (`UnknownCamera`) or **not the
photograph's size** (`CameraSize`); or it names no camera and the rule finds
**several** (`AmbiguousCamera`) or **none** (`NoCameraOfSize`). A cancel of
`progress` gives `Cancelled`.

## What else goes stale

Adding images changes the node's image table, so its index files describe
another set of images. The viewer's staleness checks already say so: a SIFT
index is current only when its image table has the node's image count and
names ([../../gui/sift-index.md § none, current,
stale](../../gui/sift-index.md#none-current-stale)), and the viewer re-derives
that when a version changes the image names; the cluster patches test the same
and are only as current as their index ([../../gui/index-files.md § When the
cluster patches are stale](../../gui/index-files.md#when-the-cluster-patches-are-stale)).

## Testing

[`add_images/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/add_images/tests.rs)
checks the camera rule on image sets built from the demo: the nearest number
of the sequence, a tie taking the image before and two images of one number
taking the first in the image name order, other directories and suffixes being
other sequences, a sequence image of another size passed over, and one,
several and no cameras of the size where there is no sequence. On the
seoul_bull v02 ground truth, whose camera varies every per-image parameter,
with its workspace moved to a temporary directory holding a copy of one
photograph, it takes that image out in memory and adds it back: the image is
unposed, has camera 0, a zero adjustment and empty depth statistics, the other
images and every point are as they were, and the result saves, verifies and
reads back with the readings and image file hash the ground truth stored for
the photograph and a zero row in each adjustment column. It checks the
thumbnail row against `thumbnail_from_rgb` of the photograph, no readings row
for a value with no conversion, a named camera overriding the rule, an empty
call returning the input, each refusal, and a cancelled call.

[`test_add_and_sort_images_rust_bindings.py`](../../../tests/rust_bindings/reconstruction/test_add_and_sort_images_rust_bindings.py)
checks the binding the same way: an image of the seoul_bull v02 ground truth
taken out in memory and added back, with and without a named camera, an empty
call, and the exception that the refusals `AlreadyPresent`, `Repeated`,
`InvalidName`, `UnknownCamera`, `Rig`, `Photograph` and `Cancelled` raise,
with the binding's own check that `cameras` is as long as `image_names`.
