use ahash::HashMap;
use anyhow::Context;
use derive_more::Constructor;
use getset::*;
use ndarray::{Array2, ArrayView2, Axis};
use serde::{Deserialize, Serialize};
use uuid::{Uuid, uuid};

use crate::{data::DataSheet, graph::{GraphNodeType, GraphNodeTypeId}, nodes::{ModelNode, ModelNodeBuilder}};

pub const ID: Uuid     = uuid!("5ccba663-0c4b-4257-ab5b-3e4a43bde23e");
pub const MASK: Uuid   = uuid!("3481d137-edf1-43d2-9654-2656ffdd4265");
pub const INPUT: Uuid  = uuid!("3064a162-7358-4ea9-a3b4-535bb0d183b4");
pub const OUTPUT: Uuid = uuid!("0f733b13-fddb-403d-a21c-44cfeedb2482");

/// Builds a `MeanPoolNode` that averages a row's token vectors, skipping padding
#[derive(Constructor, CopyGetters, Debug, Clone, Serialize, Deserialize)]
pub struct MeanPool {
    #[getset(get_copy = "pub")]
    input: (Uuid, Uuid),
    #[getset(get_copy = "pub")]
    mask: (Uuid, Uuid)
}

impl MeanPool {
    pub fn output() -> Uuid { OUTPUT }
}

#[typetag::serde]
impl ModelNodeBuilder for MeanPool {
    fn clone_box(&self) -> Box<dyn ModelNodeBuilder> { Box::new(self.clone()) }
    fn inputs(&self) -> Vec<(Uuid, (Uuid, Uuid))> { vec![(INPUT, self.input()), (MASK, self.mask())] }

    fn build(
        &self,
        _sample_data: &DataSheet,
        input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Box<dyn ModelNode>> {
        let values = *input_layer_sizes.get(&INPUT).context("Input size missing")?;
        let seq_len = *input_layer_sizes.get(&MASK).context("Mask size missing")?;
        Ok(Box::new(MeanPoolNode { seq_len, width: values / seq_len }))
    }
}

/// Average of each row's real token vectors and mask
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeanPoolNode {
    seq_len: usize,
    width: usize
}

impl MeanPoolNode {
    /// Each position's share of its row's mean: `1 / count` for real tokens, 0 for padding.
    /// Fails if `mask` is not `rows` × `seq_len`.
    fn mask_weights(&self, mask: &ArrayView2<f32>, rows: usize) -> anyhow::Result<Array2<f32>> {
        anyhow::ensure!(
            mask.dim() == (rows, self.seq_len),
            "mask is {:?}, expected {:?}", mask.dim(), (rows, self.seq_len)
        );

        // an all-padding row divides by 1 instead of 0, giving a zero vector
        let counts = mask
            .sum_axis(Axis(1))
            .mapv(|count| count.max(1.0))
            .insert_axis(Axis(1));
        Ok(mask / &counts)
    }
}

impl GraphNodeType for MeanPoolNode {
    fn type_id() -> Uuid { ID }
}

impl GraphNodeTypeId for MeanPoolNode {
    fn get_type_id(&self) -> Uuid { ID }
}

#[typetag::serde(name = "MeanPool")]
impl ModelNode for MeanPoolNode {
    fn forward(
        &self,
        inputs: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let values = inputs.get(&INPUT).context("Missing inputs")?;
        let mask = inputs.get(&MASK).context("Missing mask")?;

        // add each real position's vector times its share straight into the row's mean, skipping
        // padding so no rows × positions × width array is built
        let weights = self.mask_weights(mask, values.nrows())?;
        let mut pooled = Array2::zeros((values.nrows(), self.width));
        for ((row, weights), mut mean) in values
            .outer_iter()
            .zip(weights.outer_iter())
            .zip(pooled.outer_iter_mut())
        {
            let positions = row.to_shape((self.seq_len, self.width))?;
            for (position, &weight) in weights.iter().enumerate() {
                if weight == 0.0 { continue }
                mean.scaled_add(weight, &positions.row(position));
            }
        }

        Ok([(OUTPUT, pooled)].into_iter().collect())
    }

    fn backward(
        &mut self,
        inputs: &HashMap<Uuid, ArrayView2<f32>>,
        _outputs: &HashMap<Uuid, ArrayView2<f32>>,
        output_gradient: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let mask = inputs.get(&MASK).context("Missing mask")?;
        let gradient = output_gradient.get(&OUTPUT).context("Missing output gradients")?;
        let rows = gradient.nrows();

        // each real position gets the pooled gradient times its share, and padding gets 0
        let weights = self.mask_weights(mask, rows)?;
        let mut values_gradient = Array2::zeros((rows, self.seq_len * self.width));
        for ((weights, gradient), row) in weights
            .outer_iter()
            .zip(gradient.outer_iter())
            .zip(values_gradient.outer_iter_mut())
        {
            let mut positions = row.into_shape_with_order((self.seq_len, self.width))?;
            for (position, &weight) in weights.iter().enumerate() {
                if weight == 0.0 { continue }
                positions
                    .row_mut(position)
                    .scaled_add(weight, &gradient);
            }
        }

        // the mask isn't learned, but its link still needs a gradient (see below)
        Ok([
            (INPUT, values_gradient),
            (MASK, Array2::zeros((rows, self.seq_len)))
        ].into_iter().collect())
    }

    fn clone_box(&self) -> Box<dyn ModelNode> { Box::new(self.clone()) }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    /// A node pooling 3 positions of 2 values each.
    fn node() -> MeanPoolNode {
        MeanPoolNode { seq_len: 3, width: 2 }
    }

    /// Two rows: one with its last position padded, one all padding.
    fn rows() -> (Array2<f32>, Array2<f32>) {
        let values = array![
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0, 1.0, 2.0, 3.0]
        ];
        let mask = array![
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0]
        ];
        (values, mask)
    }

    #[test]
    fn forward_averages_real_positions() -> anyhow::Result<()> {
        let (values, mask) = rows();
        let inputs = [(INPUT, values.view()), (MASK, mask.view())]
            .into_iter()
            .collect();
        let outputs = node().forward(&inputs)?;

        // the first row averages its two real positions, the all-padding row gives zeros
        let pooled = outputs
            .get(&OUTPUT)
            .context("no pooled output")?;
        assert_eq!(pooled, &array![[2.0, 3.0], [0.0, 0.0]]);
        Ok(())
    }

    #[test]
    fn backward_shares_gradient_over_real_positions() -> anyhow::Result<()> {
        let (values, mask) = rows();
        let inputs = [(INPUT, values.view()), (MASK, mask.view())]
            .into_iter()
            .collect();
        let gradient = array![[4.0, 8.0], [1.0, 1.0]];
        let output_gradient = [(OUTPUT, gradient.view())]
            .into_iter()
            .collect();
        let gradients = node().backward(&inputs, &HashMap::default(), &output_gradient)?;

        // each real position gets half the gradient, padding gets none
        let values_gradient = gradients
            .get(&INPUT)
            .context("no values gradient")?;
        assert_eq!(values_gradient, &array![
            [2.0, 4.0, 2.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ]);

        // the mask is not learned, so its gradient is zero
        let mask_gradient = gradients
            .get(&MASK)
            .context("no mask gradient")?;
        assert_eq!(mask_gradient, &Array2::<f32>::zeros((2, 3)));
        Ok(())
    }
}
