# Sorting a reconstruction's images by name

A reconstruction lists its images in a table, and everything else names an
image by its row in that table: each observation, the image a point's distance
is measured from, each end of a distance measurement. An edit that appends
images, as adding images does ([add-images.md](add-images.md)), leaves a frame
from the middle of a capture after the last one. Sorting puts the table in
the **image name order**, the one order every code path that sorts image names
uses, and moves every per-image value and every reference to an image with it,
so the reconstruction says exactly what it said before, with each image at
another row.

The viewer's *Sort Images by Name* entry calls it and pushes the result as a
version of the node ([../../gui/edits/sort-images.md](../../gui/edits/sort-images.md)).

## Rust API

In [sort_images.rs](../../../crates/sfmtool-core/src/reconstruction/sort_images.rs),
as `sfmtool_core::reconstruction::sort_images`.

```rust
pub fn images_in_name_order(image_set: &ImageSet) -> bool;

pub fn sort_images_by_name(recon: &SfmrReconstruction) -> Result<SortedImages, SortImagesError>;

pub struct SortedImages {
    pub reconstruction: SfmrReconstruction,
    pub new_indexes: Vec<u32>, // entry i: the new index of the image that was image i
}
impl SortedImages { pub fn moved(&self) -> usize; } // images that took a new index

pub enum SortImagesError {
    Rig, // the reconstruction groups its images into rig frames
}
```

The bench's items name images by the same indexes, and
`Bench::renumber_images(new_indexes)` gives the bench as it reads after the
sort ([../bench/bench.md § Putting the images in another
order](../bench/bench.md#putting-the-images-in-another-order)).

### Why it is shaped this way

**The permutation is returned beside the value.** A caller that holds image
indexes of its own, the viewer's bench, its selection and its camera view,
has to follow each image to its new row, and the sort is the one place that
knows where each went. It is the identity when the images were in order.

**Images in order are not an error.** The call returns its input unchanged,
with its content hash, and the identity. Whether there is anything to do is a
question a menu asks every frame it is open, so `images_in_name_order` answers
it with one name comparison per image and builds nothing.

**A rig is refused.** A rig frame ties one image of each sensor together, and
a reconstruction with rig frames lists them by frame. Sorting by name could
put a frame's images apart. Adding images refuses a rig for a like reason.

### Example

```rust
use sfmtool_core::reconstruction::sort_images::{images_in_name_order, sort_images_by_name};

if !images_in_name_order(&recon.image_set) {
    let sorted = sort_images_by_name(&recon)?;
    // The image that was image 4 is now image sorted.new_indexes[4].
    let recon = sorted.reconstruction;
}
```

### Python binding

`sort_images_by_name` is bound as `SfmrReconstruction.sort_images_by_name`
([sort_images.rs](../../../crates/sfmtool-py/src/reconstruction/sort_images.rs)),
so the edit the viewer runs is available offline:

```python
sorted_recon, new_indexes = recon.sort_images_by_name()
```

`new_indexes` is a `(N,)` uint32 array, `SortedImages::new_indexes`. It leaves
this reconstruction as it was, and a rig raises `ValueError` with the error's
message. `images_in_name_order` is not bound: the images are in order exactly when
`sfmtool.workspace.image_name_order(recon.image_names)` is the identity.

## The order

The image name order is `sfmtool_archive_io::compare_image_names`
([../../formats/archive-io-crate.md § Image name
order](../../formats/archive-io-crate.md#image-name-order)): names compare by
the text before their file number, the directories included, then by the
number's value, then by the text after it, then by the whole name. So
`frame_9.jpg` comes before `frame_10.jpg`, and the images of one directory stay
together. The order is total, so the sort has one answer.

## What moves with an image

The sort is `SfmrReconstruction::subset_by_image_indices` with every image
kept, in the order `image_name_order` gives, and every point kept. Each
per-image value moves with its image:

| Value | Where it is |
|-------|-------------|
| the name, the camera index, the pose, the intrinsic adjustment, the readings | `SfmrImage` |
| the image file hashes (`embedded_patches`), or the feature tool and `.sift` content hashes (`sift_files`) | the observation source |
| the thumbnail | `thumbnails_y_x_rgb` |
| the depth statistics and the histogram | `depth_statistics`, `depth_histogram_counts` |

Every image index is renumbered:

- **each observation's image**. Each point's observations are sorted again by
  their new image index, as the format asks, and every per-observation value
  follows its observation: the keypoint or feature index, the observation
  confidence, the observation reading and the patch visibility bits. Each
  point's reference observation, an index into its own observations, is moved
  to the place its observation took, so a point renders from the same
  photograph;
- **the image a point constraint's distance is measured from**
  (`constraint_reference_images`);
- **each end of a distance measurement**, which keeps its pixel and its row;
- **each vertex of a stored edge**, which keeps its pixel, its tangent, its
  side flags and its place in its edge
  ([stored-annotations.md](stored-annotations.md));
- **the feature-to-point maps**, rebuilt for the new rows.

No point moves, so a point index means what it meant, and the per-point values
(positions, colours, errors, normals, patch frames, bitmaps, patch surface
heights and statuses, constraints) are carried as they are. The cameras and
their per-image adjustment settings are indexed by camera, not by image, and
stay. The sorted value carries no content hash, since its columns are no
longer the file's. The format does not change.

## The index files

The workspace's SIFT index and cluster patches of the images serve the sorted value as
they served the one before. The key of each is of the images in any order, and the
images of both files are matched to the value's by name ([../../gui/sift-index.md § Rows
and images](../../gui/sift-index.md#rows-and-images),
[../../gui/index-files.md](../../gui/index-files.md#the-key-of-the-cluster-patches)).

## Testing

[`sort_images/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/sort_images/tests.rs)
takes the seoul_bull v02 ground truth, whose camera varies every per-image
parameter, gives it in memory a thumbnail column whose rows differ, an
observation confidence and a patch surface whose values differ between
observations, a distance measurement, an edge and a point measured from an
image, and turns its images five
places so that none keeps its index. The sort puts the names in order and
moves all seventeen; read by name, every image's pose, camera, adjustment,
lens, readings, hash, thumbnail, depth statistics and histogram are the ones it
had, each point's observations, with their keypoints, readings, confidence and
visibility bits, and its reference observation are in the same images, and the
constraint, the measurement and the edge's vertices name the same images. The tracks are sorted by
point then image and the columns validate. Saved, it verifies, and every
section hash equals that of the value before the turn. Images in order return
the identity and the input's content hash; the image name order is checked on
names that plain string order sorts otherwise, with the `.sift` hashes of a
`sift_files` value following; and the kerry_park rig is refused.
`bench/tests/delete_image.rs` and `bench/tests/measurement.rs` check the
bench's renumbering.

[`test_add_and_sort_images_rust_bindings.py`](../../../tests/rust_bindings/reconstruction/test_add_and_sort_images_rust_bindings.py)
checks the binding: the seoul_bull v02 ground truth's images reversed and
sorted back, with `new_indexes` and every pose and point as they were, images
in order returning the identity and the content hash, and the rig refused.
