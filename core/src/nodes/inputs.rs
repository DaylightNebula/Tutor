use ahash::HashMap;
use ndarray::Array2;

use crate::data::DataStorage;

/// A node that starts the graph by reading data sheet rows, such as an input column.  Exposed
/// through [`ModelNode::as_input_node`](crate::nodes::ModelNode::as_input_node).
pub trait InputNode {
    /// Converts data sheet rows into this node's outputs, one row per data sheet row, keyed by
    /// output port.  Used in place of `forward` for every prediction and training pass.
    fn encode_inputs(&self, rows: &[&[DataStorage]]) -> anyhow::Result<HashMap<&'static str, Array2<f32>>>;
}
