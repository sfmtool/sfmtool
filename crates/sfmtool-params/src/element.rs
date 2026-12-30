// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a value per element ([`PerElement`](crate::PerElement)) is keyed by:
//! the element types, and a type that stands for each in Rust.

use std::fmt;

/// What the entries of a value per element are keyed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ElementType {
    /// A point of a reconstruction.
    Point,
    /// An image of a reconstruction.
    Image,
    /// A camera of a reconstruction, whose intrinsics one or more images share.
    Camera,
}

impl ElementType {
    /// The name on the wire: `"point"`, `"image"` or `"camera"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::Image => "image",
            Self::Camera => "camera",
        }
    }

    /// The doc of the `index` of an entry.
    pub(crate) fn index_doc(self) -> &'static str {
        match self {
            Self::Point => "The index of the point in the reconstruction the run returned.",
            Self::Image => "The index of the image in the reconstruction the run returned.",
            Self::Camera => "The index of the camera in the reconstruction the run returned.",
        }
    }
}

/// The name on the wire.
impl fmt::Display for ElementType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A type that stands for an [`ElementType`]: [`Point`], [`Image`] and
/// [`Camera`], none of which has a value.
pub trait Element {
    /// The element type it stands for.
    const TYPE: ElementType;
}

/// Stands for [`ElementType::Point`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Point {}

/// Stands for [`ElementType::Image`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Image {}

/// Stands for [`ElementType::Camera`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Camera {}

impl Element for Point {
    const TYPE: ElementType = ElementType::Point;
}

impl Element for Image {
    const TYPE: ElementType = ElementType::Image;
}

impl Element for Camera {
    const TYPE: ElementType = ElementType::Camera;
}
