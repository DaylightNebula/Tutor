use ndarray::ArrayView2;

use crate::data::DataStorage;

/// A node that ends the graph by predicting data sheet columns, such as an output column.  Exposed
/// through [`ModelNode::as_output_node`](crate::nodes::ModelNode::as_output_node).
pub trait OutputNode {
    /// The name of this output in its data set.
    fn output_name(&self) -> &str;

    /// Decode some floats to its storage equivalent.
    fn decode_storage(&self, target: ArrayView2<f32>) -> anyhow::Result<DataStorage>;

    /// Encode some storage back into floats, useful for the backward pass.
    fn encode_storage(&self, storage: DataStorage) -> anyhow::Result<Vec<f32>>;
}
