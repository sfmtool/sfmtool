// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a run reads besides its ports: the resources a caller prepares, the
//! declaration of which of them an op reads, and the typed form an op's run
//! takes them in.

use std::fmt;

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::EditedReconstruction;

use crate::error::OpError;

/// The photographs of the reconstruction on an op's port, decoded, and the
/// pool their region reads reserve from.
#[derive(Clone, Copy)]
pub struct Photographs<'a> {
    /// One view per image of the reconstruction, in its order. An image the
    /// op does not read, by its [`PhotographScope`], may hold a placeholder.
    pub images: &'a [ProjectedImage<'a>],
    /// The pool the run's region reads reserve from.
    pub pool: &'a RegionPool,
}

/// The resources a caller prepared for a run. It starts with none, and each
/// `with_` method adds one, so a caller names only what the op reads
/// ([`DynOp::reads`](crate::DynOp::reads)).
#[derive(Clone, Copy, Default)]
pub struct OpContext<'a> {
    photographs: Option<Photographs<'a>>,
}

impl<'a> OpContext<'a> {
    /// A context with no resource, for an op that reads only its ports.
    pub fn new() -> Self {
        Self::default()
    }

    /// The context with `photographs`.
    pub fn with_photographs(self, photographs: Photographs<'a>) -> Self {
        Self {
            photographs: Some(photographs),
        }
    }
}

/// Which photographs an op reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotographScope {
    /// The images that the object the op replaces observes: a live point of
    /// the reconstruction, or the track.
    Observed,
    /// Every image of the reconstruction.
    All,
}

impl PhotographScope {
    /// The images of `reconstruction` whose photographs a run on it reads, by
    /// index, ascending: every image, or those a live point observes. A caller
    /// can prepare a placeholder for any other image.
    pub fn images(self, reconstruction: &EditedReconstruction) -> Vec<usize> {
        let mut read = vec![self == PhotographScope::All; reconstruction.image_count()];
        if self == PhotographScope::Observed {
            for point in reconstruction
                .live_indexes()
                .filter_map(|index| reconstruction.point(index))
            {
                for observation in point.observations() {
                    // An observation of an image the reconstruction does not
                    // hold is the op's to refuse.
                    if let Some(read) = read.get_mut(observation.image_index as usize) {
                        *read = true;
                    }
                }
            }
        }
        (0..read.len()).filter(|&image| read[image]).collect()
    }
}

/// What an op's run reads besides its ports, declared statically so that a
/// caller can prepare it. More resources can join it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct OpReads {
    /// The photographs the run needs, or `None` for a run that reads none. A
    /// run is refused without the photographs it needs.
    pub photographs: Option<PhotographScope>,
}

impl OpReads {
    /// Nothing besides the ports.
    pub const NONE: OpReads = OpReads { photographs: None };
}

/// A resource, as [`OpError::MissingResource`] names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Resource {
    /// [`OpContext::with_photographs`].
    Photographs,
}

impl fmt::Display for Resource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Resource::Photographs => "photographs",
        })
    }
}

/// The resources of one op as a typed value, which its run takes, with their
/// declaration. A run can read only what this type holds, so an op cannot
/// read a resource it does not declare. `()` is the resources of an op that
/// reads only its ports.
pub trait Resources<'a>: Sized {
    /// The declaration.
    const READS: OpReads;

    /// The resources out of what the caller prepared.
    ///
    /// # Errors
    ///
    /// [`OpError::MissingResource`] naming a resource the run needs and
    /// `ctx` does not hold.
    fn from_context(ctx: &OpContext<'a>) -> Result<Self, OpError>;
}

impl<'a> Resources<'a> for () {
    const READS: OpReads = OpReads::NONE;

    fn from_context(_ctx: &OpContext<'a>) -> Result<Self, OpError> {
        Ok(())
    }
}

/// The resources of an op that reads the photographs of
/// [`PhotographScope::Observed`].
#[derive(Clone, Copy)]
pub struct ObservedPhotographs<'a>(pub Photographs<'a>);

/// The resources of an op that reads the photographs of
/// [`PhotographScope::All`].
#[derive(Clone, Copy)]
pub struct AllPhotographs<'a>(pub Photographs<'a>);

fn photographs<'a>(ctx: &OpContext<'a>) -> Result<Photographs<'a>, OpError> {
    ctx.photographs.ok_or(OpError::MissingResource {
        resource: Resource::Photographs,
    })
}

impl<'a> Resources<'a> for ObservedPhotographs<'a> {
    const READS: OpReads = OpReads {
        photographs: Some(PhotographScope::Observed),
    };

    fn from_context(ctx: &OpContext<'a>) -> Result<Self, OpError> {
        photographs(ctx).map(Self)
    }
}

impl<'a> Resources<'a> for AllPhotographs<'a> {
    const READS: OpReads = OpReads {
        photographs: Some(PhotographScope::All),
    };

    fn from_context(ctx: &OpContext<'a>) -> Result<Self, OpError> {
        photographs(ctx).map(Self)
    }
}
