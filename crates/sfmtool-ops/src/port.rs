// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! An op's ports: the objects it reads and writes, declared statically.

use std::sync::Arc;

use crate::error::OpError;
use crate::object::{Object, ObjectType, ObjectValue};
use crate::output::OutputValue;

/// One object an op reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Port {
    /// The port's name, as a surface shows it and a binding names it.
    pub name: &'static str,
    /// The type of the object it holds.
    pub object_type: ObjectType,
    /// What the object is to the op, in a sentence.
    pub doc: &'static str,
    /// What an output is: `None` on an input port.
    pub role: Option<PortRole>,
}

/// What an output object is, so that a surface knows what to do with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortRole {
    /// The next version of the input port it names: the viewer pushes it as
    /// a version of that input's node.
    Replaces(&'static str),
    /// A new object: the viewer adds a node for it.
    New,
}

/// An op's inputs as a typed struct: its ports, in order, and the conversion
/// from the [`ObjectValue`]s a [`DynOp`](crate::DynOp) takes, one per port in
/// that order.
pub trait Inputs: Sized {
    /// The ports, in the order the object values come in.
    const PORTS: &'static [Port];

    /// The typed struct from one object value per port.
    ///
    /// # Errors
    ///
    /// [`OpError::PortCount`] for a wrong count of objects, and
    /// [`OpError::WrongObjectType`] naming the port whose object is of
    /// another type.
    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError>;
}

/// An op's outputs as a typed value: its ports, in order, and the conversion
/// to the [`OutputValue`]s a [`DynOp`](crate::DynOp) returns, one per port in
/// that order.
pub trait Outputs {
    /// The ports, in the order the output values come in.
    const PORTS: &'static [Port];

    /// One output value per port.
    fn into_values(self) -> Vec<OutputValue>;
}

/// Checks that `objects` has one value per port of `ports`.
pub(crate) fn check_count(ports: &[Port], objects: &[ObjectValue]) -> Result<(), OpError> {
    if objects.len() == ports.len() {
        Ok(())
    } else {
        Err(OpError::PortCount {
            expected: ports.len(),
            got: objects.len(),
        })
    }
}

/// The object on port `i` of `ports`, as a `T`.
pub(crate) fn take<T: Object>(
    ports: &[Port],
    objects: &[ObjectValue],
    i: usize,
) -> Result<Arc<T>, OpError> {
    let port = &ports[i];
    let object = &objects[i];
    object.get_arc::<T>().ok_or(OpError::WrongObjectType {
        port: port.name,
        expected: port.object_type,
        got: object.object_type(),
    })
}
