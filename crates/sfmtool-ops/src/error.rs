// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Why an op did not run.

use std::fmt;

use sfmtool_core::bench::{ExpandTrackViewsError, NormalError, RefineNormalsError};
use sfmtool_params::{ParamPath, ParamsError};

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
            OpError::Normal(e) => e.fmt(f),
            OpError::RefineNormals(e) => e.fmt(f),
            OpError::NoViewSource { path } => write!(
                f,
                "`{path}`: no source of views is switched on, so there is nothing to ask \
                 for views; switch one on"
            ),
            OpError::ExpandTrackViews(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for OpError {}

impl From<ParamsError> for OpError {
    fn from(e: ParamsError) -> Self {
        OpError::Params(e)
    }
}

impl From<NormalError> for OpError {
    fn from(e: NormalError) -> Self {
        OpError::Normal(e)
    }
}

impl From<RefineNormalsError> for OpError {
    fn from(e: RefineNormalsError) -> Self {
        OpError::RefineNormals(e)
    }
}

impl From<ExpandTrackViewsError> for OpError {
    fn from(e: ExpandTrackViewsError) -> Self {
        OpError::ExpandTrackViews(e)
    }
}
