use ndarray::Array1;

use crate::data::DataStorage;

/// A node that starts the graph by reading data sheet rows, such as an input column.  Exposed
/// through [`ModelNode::as_input_node`](crate::nodes::ModelNode::as_input_node).
pub trait InputNode {

    /// What input column does this node take from our data set.
    fn input_name(&self) -> &str;

    /// Converts data sheet rows into this node's outputs, one row per data sheet row, keyed by
    /// output port.  Used in place of `forward` for every prediction and training pass.
    fn encode_inputs(&self, storage: &DataStorage) -> anyhow::Result<Array1<f32>>;
}
