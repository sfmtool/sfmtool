// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a run reads besides its ports: the workspace's cache, the resources a
//! caller prepares, the declaration of which of them an op reads, and the typed
//! form an op's run takes them in.

use std::fmt;

pub use sfmtool_core::bench::SiftIndexAbsent;
use sfmtool_core::bench::SiftIndexSource;
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::workspace::cache::{OpenSiftIndex, WorkspaceCache};
use sfmtool_core::EditedReconstruction;

use crate::error::OpError;

#[cfg(test)]
mod tests;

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

/// The SIFT index of the workspace of the reconstruction on an op's port, or
/// why the run has none. The surface asks its workspace cache for it
/// ([`WorkspaceCache::sift_index`](sfmtool_core::workspace::cache::WorkspaceCache::sift_index)),
/// which builds what is missing, and makes this of the answer. An op that reads
/// the index receives this value and decides what an absent index means for its
/// run.
#[derive(Clone, Copy)]
pub enum SiftIndex<'a> {
    /// The index, open, with the map between its rows and the
    /// reconstruction's images and every image's keypoints: the core type that
    /// the bench's track-at-pixel and nearby-tracks queries take, which a
    /// surface that runs them already builds.
    ///
    /// A hit names its image by the index's row, which
    /// [`SiftIndexSource::rows`] takes to the reconstruction's image. The
    /// keypoints have one entry per image of the reconstruction, in its
    /// order, empty for an image with no `.sift` file.
    /// [`search_descriptors`](sfmtool_core::bench::search_descriptors) takes
    /// the index, its rows and the keypoints of the one image it searches
    /// from. All are borrowed, so a surface keeps the index open and the keypoints
    /// read for as many runs as it likes.
    Present(SiftIndexSource<'a>),
    /// There is no index to read.
    Absent(SiftIndexAbsent),
}

impl<'a> From<&'a Result<OpenSiftIndex, SiftIndexAbsent>> for SiftIndex<'a> {
    /// What a workspace cache answered, as a run receives it.
    fn from(answer: &'a Result<OpenSiftIndex, SiftIndexAbsent>) -> Self {
        match answer {
            Ok(index) => Self::Present(index.source()),
            Err(absent) => Self::Absent(*absent),
        }
    }
}

/// What a run reads besides its ports: the cache of the workspace, which an op
/// that loads for itself asks as it runs, and the resources the caller
/// prepared for an op that declares them. It starts with no resource, and each
/// `with_` method adds one, so a caller names only what the run reads
/// ([`DynOp::run_reads`](crate::DynOp::run_reads), or
/// [`DynOp::reads`](crate::DynOp::reads) for a run at any settings).
///
/// An op's run is handed the context beside its resources. The resources in it
/// are read only through [`Op::Resources`](crate::Op::Resources), so a run
/// reads none that its op does not declare.
#[derive(Clone, Copy)]
pub struct OpContext<'a> {
    /// The cache of the workspace of the reconstruction on the op's port. A
    /// caller that holds the photographs decoded and has no files to read makes
    /// one with [`WorkspaceCache::with_photographs`].
    ///
    /// The normal steps read their photographs through it. Every other
    /// registered op reads the resources that the caller prepared.
    pub cache: &'a WorkspaceCache,
    photographs: Option<Photographs<'a>>,
    sift_index: Option<SiftIndex<'a>>,
}

impl<'a> OpContext<'a> {
    /// A context with `cache` and no resource, for an op that reads only its
    /// ports.
    pub fn new(cache: &'a WorkspaceCache) -> Self {
        Self {
            cache,
            photographs: None,
            sift_index: None,
        }
    }

    /// The context with `photographs`.
    pub fn with_photographs(self, photographs: Photographs<'a>) -> Self {
        Self {
            photographs: Some(photographs),
            ..self
        }
    }

    /// The context with `sift_index`: the index, or why there is none. A
    /// surface calls this for every run that reads the index, also where it
    /// found no index.
    pub fn with_sift_index(self, sift_index: SiftIndex<'a>) -> Self {
        Self {
            sift_index: Some(sift_index),
            ..self
        }
    }
}

/// Which photographs an op reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotographScope {
    /// The images that a live point of the reconstruction observes.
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

/// What an op's run reads besides its ports, so that a caller can prepare it:
/// what the op's type declares ([`Resources::READS`]), or what one run reads
/// of that ([`Op::run_reads`](crate::Op::run_reads)). More resources can join
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct OpReads {
    /// The photographs the run needs, or `None` for a run that reads none. A
    /// run is refused without the photographs it needs.
    pub photographs: Option<PhotographScope>,
    /// Whether the run reads the SIFT index. A run that does is refused
    /// without a [`SiftIndex`] in its context, and takes one that is
    /// [`SiftIndex::Absent`].
    pub sift_index: bool,
}

impl OpReads {
    /// Nothing besides the ports.
    pub const NONE: OpReads = OpReads {
        photographs: None,
        sift_index: false,
    };

    /// Every resource that `self` or `other` names, with the wider of two
    /// scopes of photographs.
    const fn union(self, other: OpReads) -> OpReads {
        let photographs = match (self.photographs, other.photographs) {
            (Some(PhotographScope::All), _) | (_, Some(PhotographScope::All)) => {
                Some(PhotographScope::All)
            }
            (Some(PhotographScope::Observed), _) | (_, Some(PhotographScope::Observed)) => {
                Some(PhotographScope::Observed)
            }
            (None, None) => None,
        };
        OpReads {
            photographs,
            sift_index: self.sift_index || other.sift_index,
        }
    }

    /// Whether `self` names a resource that `other` names.
    fn shares(self, other: OpReads) -> bool {
        (self.photographs.is_some() && other.photographs.is_some())
            || (self.sift_index && other.sift_index)
    }
}

/// A resource, as [`OpError::MissingResource`] names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Resource {
    /// [`OpContext::with_photographs`].
    Photographs,
    /// [`OpContext::with_sift_index`].
    SiftIndex,
}

impl fmt::Display for Resource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Resource::Photographs => "photographs",
            Resource::SiftIndex => "SIFT index",
        })
    }
}

/// The resources of one op as a typed value, which its run takes, with their
/// declaration. A run can read only what this type holds, so an op cannot
/// read a resource it does not declare. `()` is the resources of an op that
/// reads only its ports.
///
/// A pair `(A, B)` of resources types holds both and declares what either
/// declares. `Option<R>` declares what `R` declares and holds it only in a
/// run that reads it ([`Op::run_reads`](crate::Op::run_reads)), so it is how
/// an op's type says that a run at some settings does without a resource.
pub trait Resources<'a>: Sized {
    /// The declaration: all that a run at any settings reads.
    const READS: OpReads;

    /// What a run that takes this type reads, where the op says that the run
    /// reads `reads`: every resource the type holds whatever the run, and of
    /// those in an `Option` the ones `reads` names. The answer names nothing
    /// that [`Resources::READS`] does not, whatever `reads` is, and it is
    /// what [`Resources::for_run`] takes from the context.
    fn narrow(reads: OpReads) -> OpReads {
        let _ = reads;
        Self::READS
    }

    /// The resources of a run that reads all the type declares, out of what
    /// the caller prepared.
    ///
    /// # Errors
    ///
    /// [`OpError::MissingResource`] naming a resource the run needs and
    /// `ctx` does not hold.
    fn from_context(ctx: &OpContext<'a>) -> Result<Self, OpError>;

    /// The resources of a run that reads `reads`, out of what the caller
    /// prepared: `ctx` has to hold what [`Resources::narrow`] of `reads`
    /// names, and no more.
    ///
    /// # Errors
    ///
    /// [`OpError::MissingResource`] naming a resource the run reads and
    /// `ctx` does not hold.
    fn for_run(ctx: &OpContext<'a>, reads: OpReads) -> Result<Self, OpError> {
        let _ = reads;
        Self::from_context(ctx)
    }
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
        sift_index: false,
    };

    fn from_context(ctx: &OpContext<'a>) -> Result<Self, OpError> {
        photographs(ctx).map(Self)
    }
}

impl<'a> Resources<'a> for AllPhotographs<'a> {
    const READS: OpReads = OpReads {
        photographs: Some(PhotographScope::All),
        sift_index: false,
    };

    fn from_context(ctx: &OpContext<'a>) -> Result<Self, OpError> {
        photographs(ctx).map(Self)
    }
}

/// The SIFT index, or why the run has none. An absent index is not a
/// refusal here: the op decides. A context that was told nothing about the
/// index is refused.
impl<'a> Resources<'a> for SiftIndex<'a> {
    const READS: OpReads = OpReads {
        photographs: None,
        sift_index: true,
    };

    fn from_context(ctx: &OpContext<'a>) -> Result<Self, OpError> {
        ctx.sift_index.ok_or(OpError::MissingResource {
            resource: Resource::SiftIndex,
        })
    }
}

/// `R` in a run that reads a resource `R` declares, and `None` in a run that
/// reads none of them, which then needs none of them in its context.
impl<'a, R: Resources<'a>> Resources<'a> for Option<R> {
    const READS: OpReads = R::READS;

    fn narrow(reads: OpReads) -> OpReads {
        if reads.shares(R::READS) {
            R::narrow(reads)
        } else {
            OpReads::NONE
        }
    }

    fn from_context(ctx: &OpContext<'a>) -> Result<Self, OpError> {
        Self::for_run(ctx, Self::READS)
    }

    fn for_run(ctx: &OpContext<'a>, reads: OpReads) -> Result<Self, OpError> {
        if reads.shares(R::READS) {
            R::for_run(ctx, reads).map(Some)
        } else {
            Ok(None)
        }
    }
}

/// Both resources types. Where both declare photographs, the declaration has
/// the wider scope, and both hold the photographs the caller prepared.
impl<'a, A: Resources<'a>, B: Resources<'a>> Resources<'a> for (A, B) {
    const READS: OpReads = A::READS.union(B::READS);

    fn narrow(reads: OpReads) -> OpReads {
        A::narrow(reads).union(B::narrow(reads))
    }

    fn from_context(ctx: &OpContext<'a>) -> Result<Self, OpError> {
        Ok((A::from_context(ctx)?, B::from_context(ctx)?))
    }

    fn for_run(ctx: &OpContext<'a>, reads: OpReads) -> Result<Self, OpError> {
        Ok((A::for_run(ctx, reads)?, B::for_run(ctx, reads)?))
    }
}
