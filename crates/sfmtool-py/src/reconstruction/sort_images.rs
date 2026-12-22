// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `SfmrReconstruction.sort_images_by_name`: putting a reconstruction's images
//! in the image name order (see ``specs/core/reconstruction/sort-images.md``).

use numpy::PyArray1;
use pyo3::prelude::*;

use sfmtool_core::reconstruction::sort_images::sort_images_by_name as core_sort;

use super::sfmr_reconstruction::PySfmrReconstruction;
use crate::helpers::value_err;

#[pymethods]
impl PySfmrReconstruction {
    /// This reconstruction with its images in the image name order, and where
    /// each image went.
    ///
    /// Every per-image value moves with its image, and every image index is
    /// renumbered: each observation's image, with every per-observation
    /// column and each point's reference observation following their
    /// observation, the image each point constraint is measured from, and
    /// each distance measurement's endpoints. No point moves. The edit the
    /// viewer's *Sort Images by Name* entry runs; see
    /// ``specs/core/reconstruction/sort-images.md``.
    ///
    /// Returns:
    ///     ``(SfmrReconstruction, new_indexes)``; this object is not changed.
    ///     ``new_indexes`` is a ``(N,)`` uint32 array whose entry ``i`` is the
    ///     new index of the image that was image ``i``. Images already in
    ///     order return this reconstruction's value unchanged, with its
    ///     content hash, and the identity; a sorted value carries no content
    ///     hash.
    ///
    /// Raises:
    ///     ValueError: The reconstruction groups its images into rig frames,
    ///         whose images have to stay together.
    // A Python docstring, not Rust prose: its indented continuation
    // paragraphs read as Markdown code blocks, which rustdoc tries to parse.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    fn sort_images_by_name<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(PySfmrReconstruction, Bound<'py, PyArray1<u32>>)> {
        let recon = self.inner();
        let sorted = py.detach(|| core_sort(recon)).map_err(value_err)?;
        Ok((
            PySfmrReconstruction::new(sorted.reconstruction),
            PyArray1::from_vec(py, sorted.new_indexes),
        ))
    }
}
