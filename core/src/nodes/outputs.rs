use ahash::HashMap;
use ndarray::{Array2, ArrayView2};

use crate::{data::DataStorage, model::ColumnScore};

/// A node that ends the graph by predicting data sheet columns, such as an output column.  Exposed
/// through [`ModelNode::as_output_node`](crate::nodes::ModelNode::as_output_node).
pub trait OutputNode {
    /// Converts the expected values of data sheet rows into targets for `output_loss` and
    /// `evaluate`, one row per data sheet row.
    fn encode_targets(&self, rows: &[&[DataStorage]]) -> anyhow::Result<Array2<f32>>;

    /// Scores this node's `outputs` against `targets`, giving the loss summed over every row and
    /// the gradient of each output port, which is handed to this node's `backward`.
    fn output_loss(
        &self,
        outputs: &HashMap<&'static str, ArrayView2<f32>>,
        targets: ArrayView2<f32>
    ) -> anyhow::Result<(f32, HashMap<&'static str, Array2<f32>>)>;

    /// Scores how well this node's `outputs` predict `targets`, one score per column.
    fn evaluate(
        &self,
        outputs: &HashMap<&'static str, ArrayView2<f32>>,
        targets: ArrayView2<f32>
    ) -> anyhow::Result<Vec<ColumnScore>>;

    /// Reads this node's `outputs` back into data sheet values, one list per row, each value
    /// paired with the index of the column it predicts.
    fn decode_outputs(
        &self,
        outputs: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<Vec<Vec<(usize, DataStorage)>>>;
}
