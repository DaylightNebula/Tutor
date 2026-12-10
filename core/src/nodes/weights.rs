use ahash::HashMap;
use anyhow::Context;
use derive_more::Constructor;
use getset::{CopyGetters, Getters};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use ndarray_rand::RandomExt;
use rand::distributions::Uniform;
use serde::{Deserialize, Serialize};
use uuid::{Uuid, uuid};

use crate::{
    data::{DataSheet, DataStorage}, graph::{GraphNodeType, GraphNodeTypeId}, nodes::{
        AvailableInput, AvailableOutput, InputSize, ModelNode, ModelNodeBuilder, ModelNodeDesign, Parameter, registry::NodeType
    }
};

pub const ID: Uuid                   = uuid!("01a24e67-5182-7680-b024-c9fc0f9a256b");
pub const INPUT: Uuid                = uuid!("0472c1e5-3cf7-4e0b-b131-f138de90da2a");
pub const OUTPUT: Uuid               = uuid!("6643c8cb-5ae0-4d5d-970e-2940c7dd9379");
pub const DEPTH_PARAM: Uuid          = uuid!("8603e57c-9089-461f-a2ef-db84620aaf00");
pub const WEIGHT_DECAY_PARAM: Uuid   = uuid!("48033355-fc24-4fb6-b794-178819c0acfe");

/// Represents a weights layer that takes x inputs from the given input and gives depth
/// outputs.  The decay rate given is a small number (like 1e-2) used to slowly decay
/// weights during training to avoid getting stuck in local maxima.
#[derive(Constructor, CopyGetters, Debug, Clone, Serialize, Deserialize)]
pub struct Weights {
    #[getset(get_copy = "pub")]
    depth: usize,
    #[getset(get_copy = "pub")]
    decay: f32,
    #[getset(get_copy = "pub")]
    input: (Uuid, Uuid)
}

impl Weights {
    pub fn output() -> Uuid { OUTPUT }
}

#[typetag::serde]
impl ModelNodeBuilder for Weights {
    fn clone_box(&self) -> Box<dyn ModelNodeBuilder> { Box::new(self.clone()) }
    fn inputs(&self) -> Vec<(Uuid, (Uuid, Uuid))> { vec![(INPUT, self.input())] }

    fn build(
        &self,
        _sample_data: &DataSheet,
        input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Box<dyn ModelNode>> {
        if self.depth() < 1 { anyhow::bail!("Depth must be 1 or greater") }

        // generate initial weights and biases via randomness
        let input_count = *input_layer_sizes.get(&INPUT).context("Input size missing")?;
        let scale = (2.0 / input_count as f32).sqrt();
        let weights = Array2::random((input_count, self.depth()), Uniform::new(-scale, scale));
        let biases = Array1::zeros(self.depth());

        Ok(Box::new(WeightsNode {
            weights, biases,
            training_info: None,
            weight_decay: self.decay(),
            depth: self.depth()
        }))
    }
}

#[derive(Clone, Debug, Getters, CopyGetters, Serialize, Deserialize)]
pub struct WeightsNode {
    #[getset(get = "pub")]
    weights: Array2<f32>,
    #[getset(get = "pub")]
    biases: Array1<f32>,
    #[serde(skip, default)]
    #[getset(get = "pub")]
    training_info: Option<WeightsTrainingInfo>,
    #[getset(get_copy = "pub")]
    weight_decay: f32,
    #[getset(get_copy = "pub")]
    depth: usize
}

#[derive(Clone, Debug)]
pub struct WeightsTrainingInfo {
    gradient_weights: Array2<f32>,
    gradient_biases: Array1<f32>
}

inventory::submit! { NodeType::of::<WeightsNode>(ID, "Weights") }

impl GraphNodeType for WeightsNode {
    fn type_id() -> Uuid { ID }
}

impl ModelNodeDesign for WeightsNode {
    /// The number of outputs and the weight decay strength.
    fn available_params(_params: &HashMap<Uuid, DataStorage>) -> HashMap<Uuid, Parameter> {
        [
            (DEPTH_PARAM, Parameter::new("Depth".to_string(), DataStorage::Integer(1))),
            (WEIGHT_DECAY_PARAM, Parameter::new("Weight Decay".to_string(), DataStorage::Decimal(0.0)))
        ].into_iter().collect()
    }

    /// One input port, as wide as whatever feeds it.
    fn inputs(_params: &HashMap<Uuid, DataStorage>) -> anyhow::Result<HashMap<Uuid, AvailableInput>> {
        Ok([(INPUT, AvailableInput::new("Input".to_string(), InputSize::Inherited))].into_iter().collect())
    }

    /// One output port, `depth` wide.
    fn outputs(params: &HashMap<Uuid, DataStorage>, _prev_layer_sizes: &HashMap<Uuid, usize>) -> anyhow::Result<HashMap<Uuid, AvailableOutput>> {
        let DataStorage::Integer(depth) = params.get(&DEPTH_PARAM)
            .context("Missing depth param")?
            else { anyhow::bail!("Depth parameter invalid type") };
        let depth = *depth as usize;
        if depth < 1 { anyhow::bail!("Depth must be 1 or greater") }

        Ok([(OUTPUT, AvailableOutput::new("Scores".to_string(), depth))].into_iter().collect())
    }

    /// Randomizes weights sized to the input port's width.
    fn new(
        _sample_data: &DataSheet,
        params: &HashMap<Uuid, DataStorage>,
        input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Self> {
        // load critical parameters
        let DataStorage::Decimal(weight_decay) = params.get(&WEIGHT_DECAY_PARAM)
            .context("Missing weight decay param")?
            else { anyhow::bail!("Weight decay parameter invalid type") };
        let DataStorage::Integer(depth) = params.get(&DEPTH_PARAM)
            .context("Missing depth param")?
            else { anyhow::bail!("Depth parameter invalid type") };

        // convert inputs to something usable
        let weight_decay = *weight_decay;
        let depth = *depth as usize;
        if depth < 1 { anyhow::bail!("Depth must be 1 or greater") }

        // generate initial weights and biases via randomness
        let input_count = *input_layer_sizes.get(&INPUT).context("Input size missing")?;
        let scale = (2.0 / input_count as f32).sqrt();
        let weights = Array2::random((input_count, depth), Uniform::new(-scale, scale));
        let biases = Array1::zeros(depth);

        Ok(Self {
            weights, biases,
            training_info: None,
            weight_decay,
            depth
        })
    }
}

impl GraphNodeTypeId for WeightsNode {
    fn get_type_id(&self) -> Uuid { ID }
}

#[typetag::serde(name = "Weights")]
impl ModelNode for WeightsNode {
    /// Weighted sum of the input port plus the biases.
    fn forward(&self, inputs: &HashMap<Uuid, ArrayView2<f32>>) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let inputs = inputs.get(&INPUT).context("Missing inputs")?;

        let result = inputs.dot(&self.weights) + &self.biases;
        Ok([(OUTPUT, result)].into_iter().collect())
    }

    /// Adds the batch's gradients to the running totals and gives the input port's gradient.
    fn backward(
        &mut self,
        inputs: &HashMap<Uuid, ArrayView2<f32>>,
        _outputs: &HashMap<Uuid, ArrayView2<f32>>,
        output_gradients: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let inputs = inputs.get(&INPUT).context("Missing inputs")?;
        let output_gradients = output_gradients.get(&OUTPUT).context("Missing output gradients")?;

        let training_info = self.training_info
            .get_or_insert_with(|| WeightsTrainingInfo {
                gradient_weights: Array2::zeros(self.weights.raw_dim()),
                gradient_biases: Array1::zeros(self.biases.raw_dim())
            });

        training_info.gradient_weights += &inputs.t().dot(output_gradients);
        training_info.gradient_biases += &output_gradients.sum_axis(Axis(0));

        let input_gradients = output_gradients.dot(&self.weights.t());
        Ok([(INPUT, input_gradients)].into_iter().collect())
    }

    /// Steps the weights against the averaged gradients.
    fn training_step(&mut self, learning_rate: f32, n: f32) -> anyhow::Result<()> {
        let training_info = self.training_info.as_mut()
            .context("Training info not initialized before training_step")?;

        self.weights.zip_mut_with(&training_info.gradient_weights, |weight, gradient| {
            *weight -= learning_rate * (gradient / n + self.weight_decay * *weight);
        });
        self.biases.zip_mut_with(&training_info.gradient_biases, |bias, gradient| {
            *bias -= learning_rate * gradient / n;
        });

        training_info.gradient_weights.fill(0.0);
        training_info.gradient_biases.fill(0.0);

        Ok(())
    }

    fn clone_box(&self) -> Box<dyn ModelNode> {
        Box::new(self.clone())
    }
}
