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
    /// Each position's share of its row's mean: `1 / count` for real tokens, 0 for padding
    fn mask_weights(&self, mask: &ArrayView2<f32>) -> anyhow::Result<Array2<f32>> {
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

        // view as rows × positions × width, weight each position, then sum over positions
        let values = values.to_shape((values.nrows(), self.seq_len, self.width))?;
        let weights = self
            .mask_weights(mask)?
            .insert_axis(Axis(2));
        let pooled = (&values * &weights).sum_axis(Axis(1));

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
        let weights = self
            .mask_weights(mask)?
            .insert_axis(Axis(2));
        let values_gradient = (&weights * &gradient.view().insert_axis(Axis(1)))
            .into_shape_with_order((rows, self.seq_len * self.width))?;

        // the mask isn't learned, but its link still needs a gradient (see below)
        Ok([
            (INPUT, values_gradient),
            (MASK, Array2::zeros((rows, self.seq_len)))
        ].into_iter().collect())
    }

    fn clone_box(&self) -> Box<dyn ModelNode> { Box::new(self.clone()) }
}
