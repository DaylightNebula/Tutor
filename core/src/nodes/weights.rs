use ahash::HashMap;
use anyhow::Context;
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{
    data::{DataSheet, DataStorage},
    layers::{Layer, weights::Weights},
    nodes::{
        AvailableInput, AvailableOutput, AvailableParam, INPUT_PORT, InputSize, ModelNode, ModelNodeConstructor,
        OUTPUT_PORT, Params, PortSizes, port, registry::NodeType, single_port
    }
};

/// Name of the param holding the number of outputs.
const DEPTH_PARAM: &str = "depth";

/// Name of the param holding the weight decay strength.
const WEIGHT_DECAY_PARAM: &str = "weight_decay";

/// A fully connected layer, every output a weighted sum of every input plus a bias, run by a
/// [`Weights`] layer.
///
/// Fields:
/// * layer: The weights, sized and randomized when the node is created.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightsNode {
    layer: Weights
}

inventory::submit! { NodeType::of::<WeightsNode>("Weights", "Weights") }

impl ModelNodeConstructor for WeightsNode {

    /// The number of outputs and the weight decay strength.
    fn available_params() -> HashMap<&'static str, AvailableParam> {
        [
            (DEPTH_PARAM, AvailableParam::new("Depth".to_string(), DataStorage::Integer(1))),
            (WEIGHT_DECAY_PARAM, AvailableParam::new("Weight Decay".to_string(), DataStorage::Decimal(0.0)))
        ]
            .into_iter()
            .collect()
    }

    /// One input port, as wide as whatever feeds it.
    fn inputs(_params: &Params) -> anyhow::Result<HashMap<&'static str, AvailableInput>> {
        Ok(single_port(INPUT_PORT, AvailableInput::new("Input".to_string(), InputSize::Inherited)))
    }

    /// One output port, `depth` wide.
    fn outputs(params: &Params, _prev_layer_sizes: &PortSizes) -> anyhow::Result<HashMap<&'static str, AvailableOutput>> {
        Ok(single_port(OUTPUT_PORT, AvailableOutput::new("Scores".to_string(), depth(params)?)))
    }

    /// Randomizes weights sized to the input port's width.
    fn new(sample_data: &DataSheet, params: &Params, prev_layer_sizes: &PortSizes) -> anyhow::Result<Self> {
        let weight_decay = match port(params, WEIGHT_DECAY_PARAM).context("missing weight decay param")? {
            DataStorage::Decimal(weight_decay) => *weight_decay,
            other => anyhow::bail!("weight decay must be a decimal but got {other:?}")
        };

        let mut layer = Weights::random(depth(params)?, weight_decay);
        layer.prepare_train(sample_data, *port(prev_layer_sizes, INPUT_PORT)?)?;
        Ok(Self { layer })
    }
}

#[typetag::serde(name = "Weights")]
impl ModelNode for WeightsNode {

    /// Weighted sum of the input port plus the biases.
    fn forward(&self, inputs: &HashMap<&'static str, ArrayView2<f32>>) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        Ok(single_port(OUTPUT_PORT, self.layer.transform(*port(inputs, INPUT_PORT)?)?))
    }

    /// Adds the batch's gradients to the running totals and gives the input port's gradient.
    fn backward(
        &mut self,
        inputs: &HashMap<&'static str, ArrayView2<f32>>,
        outputs: &HashMap<&'static str, ArrayView2<f32>>,
        output_gradient: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        let input_gradient = self.layer.back_propagate(
            *port(inputs, INPUT_PORT)?,
            *port(outputs, OUTPUT_PORT)?,
            *port(output_gradient, OUTPUT_PORT)?
        )?;
        Ok(single_port(INPUT_PORT, input_gradient))
    }

    /// Steps the weights against the averaged gradients.
    fn training_step(&mut self, learning_rate: f32, n: f32) -> anyhow::Result<()> {
        self.layer.perform_epoch_step(learning_rate, n)
    }

    /// `depth` outputs.
    fn output_sizes(&self) -> PortSizes {
        single_port(OUTPUT_PORT, self.layer.depth())
    }
}

/// The depth param as a number of outputs, at least 1.
fn depth(params: &Params) -> anyhow::Result<usize> {
    match port(params, DEPTH_PARAM).context("missing depth param")? {
        DataStorage::Integer(depth) if *depth >= 1 => Ok(*depth as usize),
        other => anyhow::bail!("depth must be a positive integer but got {other:?}")
    }
}
