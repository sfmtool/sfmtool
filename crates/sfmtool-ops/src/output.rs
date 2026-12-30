// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a run did on an op's output ports, typed and type-erased.

use std::sync::Arc;

use sfmtool_core::reconstruction::PointMap;

use crate::object::{Object, ObjectValue};

/// What a run did on an output port that replaces an input, a `T`, in an op's
/// typed [`Outputs`](crate::Outputs).
#[derive(Debug, Clone)]
pub enum Replaced<T: Object> {
    /// The run changed nothing, and the input stands as it was given. There is
    /// no next version to keep, and nothing is renumbered: an index the caller
    /// holds, and an index in the run's values, both name the elements of the
    /// input. A reconstruction with pending edits is never answered so: a run
    /// that changes nothing else merges them, and gives the merged one as
    /// [`Replaced::Next`].
    Unchanged,
    /// The next version of the input. A reconstruction here has no pending
    /// edits.
    Next {
        /// The next version.
        object: Arc<T>,
        /// Where each element of the input is in it.
        maps: T::Maps,
        /// Whether the run changed nothing, so that the next version is the
        /// input with its pending edits merged and otherwise the same. Always
        /// `false` for a track, which has no pending edits.
        only_merged: bool,
    },
}

impl<T: Object> Replaced<T> {
    /// Whether the run found nothing to change: the input stands, or the next
    /// version differs from it only in that the pending edits are merged.
    pub fn changed_nothing(&self) -> bool {
        match self {
            Replaced::Unchanged => true,
            Replaced::Next { only_merged, .. } => *only_merged,
        }
    }
}

/// The index maps of a next version, of any object type: for each sort of
/// element that has a map, where each element of the input is in the next
/// version. Made from the [`Object::Maps`] of its object type.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IndexMaps {
    points: Option<PointMap>,
}

impl IndexMaps {
    /// The map of a reconstruction's points, which the next version of a
    /// reconstruction has and that of a track does not.
    pub fn points(&self) -> Option<&PointMap> {
        self.points.as_ref()
    }

    /// The map of the points alone.
    pub(crate) fn of_points(points: PointMap) -> Self {
        Self {
            points: Some(points),
        }
    }

    /// [`IndexMaps::points`], without a copy.
    pub(crate) fn into_points(self) -> Option<PointMap> {
        self.points
    }
}

/// The maps of an object type that states none.
impl From<()> for IndexMaps {
    fn from((): ()) -> Self {
        Self::default()
    }
}

/// What a run did on one output port, of any role and object type: what a
/// [`DynOp`](crate::DynOp) returns for each.
#[derive(Debug, Clone)]
pub enum OutputValue {
    /// On a port that replaces an input: the input stands as it was given,
    /// which for a reconstruction means that it has no pending edits.
    Unchanged,
    /// On a port that replaces an input: its next version.
    Next {
        /// The next version.
        object: ObjectValue,
        /// Where each element of the input is in it.
        maps: IndexMaps,
        /// Whether the run changed nothing but merged the input's pending
        /// edits, as in [`Replaced::Next`].
        only_merged: bool,
    },
    /// On a [`PortRole::New`](crate::PortRole::New) port: the objects the run
    /// made, in order. They have no earlier version, and so no maps.
    New(Vec<ObjectValue>),
}

impl<T: Object> From<Replaced<T>> for OutputValue {
    fn from(output: Replaced<T>) -> Self {
        match output {
            Replaced::Unchanged => OutputValue::Unchanged,
            Replaced::Next {
                object,
                maps,
                only_merged,
            } => OutputValue::Next {
                object: ObjectValue::from_arc(object),
                maps: maps.into(),
                only_merged,
            },
        }
    }
}

#[cfg(test)]
mod tests;
