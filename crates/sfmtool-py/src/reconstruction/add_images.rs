// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `SfmrReconstruction.add_images`: appending photographs of the workspace to
//! a reconstruction as images without poses (see
//! ``specs/core/reconstruction/add-images.md``).

use pyo3::exceptions::{PyInterruptedError, PyOSError, PyValueError};
use pyo3::prelude::*;

use sfmtool_core::reconstruction::add_images::{
    add_images as core_add_images, AddImagesError, ImageToAdd,
};

use super::sfmr_reconstruction::PySfmrReconstruction;
use crate::progress::{run, PyProgress, Watch};

/// `e` as Python raises it: a cancelled call is an `InterruptedError`, a
/// photograph that is missing or could not be read or decoded an `OSError`,
/// as `DemoScene` and the patch-surface drop raise one, and every
/// other refusal, a property of the reconstruction or of the names and
/// cameras given, a `ValueError`; each carries `e`'s message.
fn add_images_err(e: AddImagesError) -> PyErr {
    match e {
        AddImagesError::Cancelled => PyInterruptedError::new_err(e.to_string()),
        AddImagesError::Photograph { .. } => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

#[pymethods]
impl PySfmrReconstruction {
    /// Add photographs of the workspace to this reconstruction as images
    /// without poses, appended in the order given.
    ///
    /// Each new image is the photograph at the workspace directory joined
    /// with its image name. It has a NaN pose and no observations, a zero
    /// intrinsic adjustment, its sharpness and gradient structure tensor
    /// where the reconstruction records an ``image_to_gray`` conversion, the
    /// XXH128 of the photograph's bytes, a thumbnail where the reconstruction
    /// carries thumbnails, and the depth statistics of an image that observes
    /// nothing. The existing images keep their indexes, and every point and
    /// observation is carried over as it is. The edit the viewer's *Add
    /// Images* entry runs; see ``specs/core/reconstruction/add-images.md``.
    ///
    /// Args:
    ///     image_names: The image names to add, each a path relative to the
    ///         workspace directory with ``/`` between its components.
    ///     cameras: The camera to read each image through, a list as long as
    ///         ``image_names``, an entry ``None`` for the camera of the image
    ///         of its sequence nearest in file number among those whose camera
    ///         is the photograph's size, or of the one camera of that size.
    ///         ``None`` gives every image the camera that rule chooses.
    ///     progress: A ``Progress`` to report the photographs read through
    ///         and to cancel by, or ``None``.
    ///
    /// Returns:
    ///     A new ``SfmrReconstruction``; this object is not changed. An empty
    ///     ``image_names`` returns this reconstruction's value unchanged, with
    ///     its content hash.
    ///
    /// Raises:
    ///     ValueError: ``cameras`` is not as long as ``image_names``; the
    ///         reconstruction groups its images into rig frames, its
    ///         observations are ``.sift`` feature indexes, it has no workspace
    ///         directory, or its colour model is not in step with its images
    ///         and cameras; or a name is not an image name, is an image of the
    ///         reconstruction already or is given twice, its camera does not
    ///         exist or is not the photograph's size, or no camera was given
    ///         and none or several have the photograph's size. The first
    ///         refusal refuses the whole call and names its image.
    ///     OSError: A photograph is missing or could not be read or decoded.
    ///     InterruptedError: ``progress`` was cancelled.
    // A Python docstring, not Rust prose: its indented continuation
    // paragraphs read as Markdown code blocks, which rustdoc tries to parse.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[pyo3(signature = (image_names, cameras = None, *, progress = None))]
    fn add_images(
        &self,
        py: Python<'_>,
        image_names: Vec<String>,
        cameras: Option<Vec<Option<u32>>>,
        progress: Option<PyRef<'_, PyProgress>>,
    ) -> PyResult<PySfmrReconstruction> {
        let cameras = match cameras {
            Some(cameras) if cameras.len() != image_names.len() => {
                return Err(PyValueError::new_err(format!(
                    "add_images(): cameras has {} entries and image_names has {}",
                    cameras.len(),
                    image_names.len()
                )));
            }
            Some(cameras) => cameras,
            None => vec![None; image_names.len()],
        };
        let images: Vec<ImageToAdd> = image_names
            .into_iter()
            .zip(cameras)
            .map(|(name, camera)| ImageToAdd { name, camera })
            .collect();
        let recon = self.inner();
        // The photographs are decoded on the rayon pool.
        let added = run(py, progress.as_deref(), Watch::Polled, |p| {
            core_add_images(recon, &images, p)
        })?
        .map_err(add_images_err)?;
        Ok(PySfmrReconstruction::new(added))
    }
}
