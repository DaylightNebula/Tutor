use ahash::HashMap;
use anyhow::Context;
use derive_more::Constructor;
use getset::CopyGetters;
use ndarray::{Array2, ArrayView2, Zip};
use serde::{Deserialize, Serialize};
use uuid::{Uuid, uuid};

use crate::{
    data::{DataSheet, DataStorage}, graph::{GraphNodeType, GraphNodeTypeId}, nodes::{
        AvailableInput, AvailableOutput, InputSize, ModelNode, ModelNodeBuilder, ModelNodeDesign, Parameter, registry::NodeType
    }
};

pub const ID: Uuid       = uuid!("01a24e67-0e46-72db-b454-116e7187b938");
pub const INPUT: Uuid    = uuid!("2346d47a-a6f0-4723-8cbc-c37dba877a16");
pub const OUTPUT: Uuid   = uuid!("99acdbbf-e36d-4748-8dcb-f4ec2f4ef7c6");

/// Simple layer that takes x inputs and gives x outputs from the given input
/// node ID and input ID, then copies each input into the output buffer making
/// all negative values zero.
#[derive(Constructor, CopyGetters, Debug, Clone, Serialize, Deserialize)]
pub struct ZeroNegative {
    #[getset(get_copy = "pub")]
    input: (Uuid, Uuid)
}

impl ZeroNegative {
    pub fn output() -> Uuid { OUTPUT }
}

#[typetag::serde]
impl ModelNodeBuilder for ZeroNegative {
    fn clone_box(&self) -> Box<dyn ModelNodeBuilder> { Box::new(self.clone()) }
    fn inputs(&self) -> Vec<(Uuid, (Uuid, Uuid))> { vec![(INPUT, self.input())] }

    fn build(
        &self,
        _sample_data: &DataSheet,
        input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Box<dyn ModelNode>> {
        let width = input_layer_sizes.values().sum();
        Ok(Box::new(ZeroNegativeNode { width }))
    }
}

/// Replaces every negative input with 0 (ReLU), run by a [`ZeroNegative`] layer.
///
/// Fields:
/// * width: The width of the input port, and so of the output port.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZeroNegativeNode {
    width: usize
}

inventory::submit! { NodeType::of::<ZeroNegativeNode>(ID, "Zero Negative (ReLU)") }

impl GraphNodeType for ZeroNegativeNode {
    fn type_id() -> Uuid { ID }
}

impl ModelNodeDesign for ZeroNegativeNode {
    /// No settings.
    fn available_params(_params: &HashMap<Uuid, DataStorage>) -> HashMap<Uuid, Parameter> {
        HashMap::default()
    }

    /// One input port, as wide as whatever feeds it.
    fn inputs(_params: &HashMap<Uuid, DataStorage>) -> anyhow::Result<HashMap<Uuid, AvailableInput>> {
        Ok([(INPUT, AvailableInput::new("Input".to_string(), InputSize::Inherited))].into_iter().collect())
    }

    /// One output port, as wide as the input port.
    fn outputs(_params: &HashMap<Uuid, DataStorage>, prev_layer_sizes: &HashMap<Uuid, usize>) -> anyhow::Result<HashMap<Uuid, AvailableOutput>> {
        let width = *prev_layer_sizes.get(&INPUT).context("No input provided")?;
        Ok([(OUTPUT, AvailableOutput::new("Output".to_string(), width))].into_iter().collect())
    }

    /// Records the input port's width, there is nothing else to prepare.
    fn new(_sample_data: &DataSheet, _params: &HashMap<Uuid, DataStorage>, prev_layer_sizes: &HashMap<Uuid, usize>) -> anyhow::Result<Self> {
        let width = *prev_layer_sizes.get(&INPUT).context("No input provided")?;
        Ok(Self { width })
    }
}

impl GraphNodeTypeId for ZeroNegativeNode {
    fn get_type_id(&self) -> Uuid { ID }
}

#[typetag::serde(name = "ZeroNegative")]
impl ModelNode for ZeroNegativeNode {
    /// Replaces every negative value of the input port with 0.
    fn forward(&self, inputs: &HashMap<Uuid, ArrayView2<f32>>) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let transformed = inputs.get(&INPUT)
            .context("context")?
            .mapv(|x| x.max(0.0));

        Ok([(OUTPUT, transformed)].into_iter().collect())
    }

    /// Passes back the gradient of every positive input and 0 for every other.
    fn backward(
        &mut self,
        inputs: &HashMap<Uuid, ArrayView2<f32>>,
        _outputs: &HashMap<Uuid, ArrayView2<f32>>,
        output_gradient: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let mut input_gradient = output_gradient.get(&OUTPUT)
            .context("No previous outputs")?
            .to_owned();
        let inputs = inputs.get(&INPUT)
            .context("No inputs provided")?;
        Zip::from(&mut input_gradient)
            .and(inputs)
            .for_each(|gradient, &x| if x <= 0.0 { *gradient = 0.0 });

        Ok([(INPUT, input_gradient)].into_iter().collect())
    }

    fn clone_box(&self) -> Box<dyn ModelNode> {
        Box::new(self.clone())
    }
}
