// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The objects an op reads and writes, and their types.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use sfmtool_core::bench::EditableTrack;
use sfmtool_core::reconstruction::PointMap;
use sfmtool_core::EditedReconstruction;

/// The type of an object on a port.
///
/// A closed enum, since every object type lives in this workspace: a surface
/// matches on it exhaustively, so a new object type shows every place that
/// has to handle it. Only the types the ops so far read and write are here;
/// an image set, a camera rig or a mesh joins when an op takes one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectType {
    /// A reconstruction, carried as an [`EditedReconstruction`]: a base value
    /// and the point edits not yet merged into it.
    Reconstruction,
    /// A track on the bench, an [`EditableTrack`].
    Track,
}

impl ObjectType {
    /// The type's name on the wire: `reconstruction` or `track`.
    pub fn name(self) -> &'static str {
        match self {
            ObjectType::Reconstruction => "reconstruction",
            ObjectType::Track => "track",
        }
    }
}

impl fmt::Display for ObjectType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A Rust type that an [`ObjectValue`] carries, with its [`ObjectType`].
pub trait Object: Any + Send + Sync {
    /// The object type of a value of this Rust type.
    const TYPE: ObjectType;
}

impl Object for EditedReconstruction {
    const TYPE: ObjectType = ObjectType::Reconstruction;
}

impl Object for EditableTrack {
    const TYPE: ObjectType = ObjectType::Track;
}

/// An object on an input port, of any object type: what
/// [`DynOp`](crate::DynOp) takes. Cloning it shares the object.
#[derive(Clone)]
pub struct ObjectValue {
    object_type: ObjectType,
    payload: Arc<dyn Any + Send + Sync>,
}

impl ObjectValue {
    /// `object` as an object value.
    pub fn new<T: Object>(object: T) -> Self {
        Self::from_arc(Arc::new(object))
    }

    /// A shared `object` as an object value, without copying it.
    pub fn from_arc<T: Object>(object: Arc<T>) -> Self {
        Self {
            object_type: T::TYPE,
            payload: object,
        }
    }

    /// The object's type.
    pub fn object_type(&self) -> ObjectType {
        self.object_type
    }

    /// The object, when it is a `T`.
    pub fn get<T: Object>(&self) -> Option<&T> {
        self.payload.downcast_ref()
    }

    /// The shared object, when it is a `T`.
    pub fn get_arc<T: Object>(&self) -> Option<Arc<T>> {
        Arc::clone(&self.payload).downcast().ok()
    }
}

impl fmt::Debug for ObjectValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ObjectValue")
            .field("object_type", &self.object_type)
            .finish_non_exhaustive()
    }
}

/// What a run did on an output port that replaces an input: left the input
/// as it was, or wrote its next version, one variant per object type. A next
/// reconstruction always comes with its map, so a surface can push it as a
/// version and carry a selection over without knowing the op.
#[derive(Debug, Clone)]
pub enum OutputValue {
    /// The run changed nothing: the input stands as it was given, and there
    /// is no next version to keep.
    Unchanged,
    /// The next version of a reconstruction.
    Reconstruction {
        /// The reconstruction, with no pending point edits.
        next: Arc<EditedReconstruction>,
        /// Where each point of the input is in it: an index of the input as
        /// it was given, pending point edits included, to an index of
        /// `next`.
        map: PointMap,
    },
    /// The next version of a track.
    Track(Arc<EditableTrack>),
}
