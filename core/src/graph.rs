//! Models built from a graph of [`ModelNode`](crate::nodes::ModelNode)s wired port to port, laid
//! out with a [`GraphDesigner`](designer::GraphDesigner) and built into a
//! [`GraphModel`](model::GraphModel).

pub mod designer;
pub mod model;
