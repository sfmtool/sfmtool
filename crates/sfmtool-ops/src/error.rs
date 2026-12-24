// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Why an op did not run.

use std::fmt;

use sfmtool_core::bench::{ExpandTrackViewsError, NormalError, RefineNormalsError};
use sfmtool_core::reconstruction::prune_covered::PruneCoveredError;
use sfmtool_params::{ParamPath, ParamsError};
use sfmtool_progress::Cancelled;

use crate::context::Resource;
use crate::object::ObjectType;

/// Why an op refused to run, or failed.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum OpError {
    /// A param is of the wrong type, out of its range or unknown; the
    /// error names its path.
    Params(ParamsError),
    /// The op was given a different count of objects than it has ports.
    PortCount {
        /// The op's count of ports.
        expected: usize,
        /// The count of objects given.
        got: usize,
    },
    /// An object of another type was given for a port.
    WrongObjectType {
        /// The port's name.
        port: &'static str,
        /// The port's object type.
        expected: ObjectType,
        /// The object type given.
        got: ObjectType,
    },
    /// A param names a point by an index that names no live point of the
    /// input: a deleted or replaced one, or one past the last.
    NoSuchPoint {
        /// The path of the index in the params, `point_indexes[1]`.
        path: ParamPath,
        /// The input port whose object the index numbers.
        port: &'static str,
        /// The index given.
        point: u32,
    },
    /// The context the run was given lacks a resource the op needs.
    MissingResource {
        /// The resource.
        resource: Resource,
    },
    /// The run was asked to stop, and it did, so it wrote nothing. Every
    /// op's own cancelled error converts to this one.
    Cancelled,
    /// A normal step refused the track or its settings, or failed.
    Normal(NormalError),
    /// Refine All Normals refused the reconstruction or its settings, or
    /// failed.
    RefineNormals(RefineNormalsError),
    /// Expand All Track Views has every source of views switched off, so
    /// there is nothing to ask for views.
    NoViewSource {
        /// The path of a source's switch in the params, `geometry.enabled`.
        path: ParamPath,
    },
    /// Expand All Track Views refused the reconstruction or its settings, or
    /// failed.
    ExpandTrackViews(ExpandTrackViewsError),
    /// Prune Covered Observations refused the reconstruction or its
    /// settings.
    PruneCovered(PruneCoveredError),
}

impl OpError {
    /// The same error where the params are themselves at `at` in a larger
    /// value: a path it names in the params is under `at`.
    pub fn under(self, at: &ParamPath) -> Self {
        match self {
            OpError::Params(e) => OpError::Params(e.under(at)),
            OpError::NoSuchPoint { path, port, point } => OpError::NoSuchPoint {
                path: at.join(&path),
                port,
                point,
            },
            OpError::NoViewSource { path } => OpError::NoViewSource {
                path: at.join(&path),
            },
            e => e,
        }
    }
}

impl fmt::Display for OpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpError::Params(e) => write!(f, "bad params: {e}"),
            OpError::PortCount { expected, got } => write!(
                f,
                "the op takes {expected} object(s), one per port, but was given {got}"
            ),
            OpError::WrongObjectType {
                port,
                expected,
                got,
            } => write!(f, "port `{port}` takes a {expected}, not a {got}"),
            OpError::NoSuchPoint { path, port, point } => write!(
                f,
                "`{path}`: the reconstruction on port `{port}` has no point {point}"
            ),
            OpError::MissingResource { resource } => write!(
                f,
                "the operation reads the {resource}, and the run was given none"
            ),
            OpError::Cancelled => write!(
                f,
                "the operation was asked to stop before it had an answer, so nothing was written"
            ),
            OpError::Normal(e) => e.fmt(f),
            OpError::RefineNormals(e) => e.fmt(f),
            OpError::NoViewSource { path } => write!(
                f,
                "`{path}`: no source of views is switched on, so there is nothing to ask \
                 for views; switch one on"
            ),
            OpError::ExpandTrackViews(e) => e.fmt(f),
            OpError::PruneCovered(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for OpError {}

impl From<ParamsError> for OpError {
    fn from(e: ParamsError) -> Self {
        OpError::Params(e)
    }
}

impl From<Cancelled> for OpError {
    fn from(_: Cancelled) -> Self {
        OpError::Cancelled
    }
}

impl From<NormalError> for OpError {
    fn from(e: NormalError) -> Self {
        match e {
            NormalError::Cancelled => OpError::Cancelled,
            e => OpError::Normal(e),
        }
    }
}

impl From<RefineNormalsError> for OpError {
    fn from(e: RefineNormalsError) -> Self {
        match e {
            RefineNormalsError::Cancelled => OpError::Cancelled,
            e => OpError::RefineNormals(e),
        }
    }
}

/// With every source of views switched off, the refusal names the switch.
impl From<ExpandTrackViewsError> for OpError {
    fn from(e: ExpandTrackViewsError) -> Self {
        match e {
            ExpandTrackViewsError::Cancelled => OpError::Cancelled,
            ExpandTrackViewsError::NoSource => OpError::NoViewSource {
                path: ParamPath::root().key("geometry").key("enabled"),
            },
            e => OpError::ExpandTrackViews(e),
        }
    }
}

impl From<PruneCoveredError> for OpError {
    fn from(e: PruneCoveredError) -> Self {
        match e {
            PruneCoveredError::Cancelled => OpError::Cancelled,
            e => OpError::PruneCovered(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn under_moves_every_path_into_the_params_and_no_other() {
        let at = ParamPath::root().key("params");
        let point = |path| OpError::NoSuchPoint {
            path,
            port: "reconstruction",
            point: 7,
        };
        let index = ParamPath::root().key("point_indexes").index(1);
        assert_eq!(
            point(index.clone()).under(&at),
            point(at.key("point_indexes").index(1))
        );
        assert_eq!(
            OpError::NoViewSource {
                path: index.clone()
            }
            .under(&at),
            OpError::NoViewSource {
                path: at.join(&index)
            }
        );
        assert_eq!(OpError::Cancelled.under(&at), OpError::Cancelled);
    }
}
