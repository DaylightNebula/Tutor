use ahash::HashMap;
use anyhow::Context;
use ndarray::{Array2, ArrayView2, Axis, s};
use serde::{Deserialize, Serialize};
use uuid::{Uuid, uuid};

use crate::{
    data::{DataSheet, DataStorage}, graph::{GraphNodeTypeId, GraphNodeType}, nodes::{
        AvailableInput, AvailableOutput, InputSize, ModelNode, ModelNodeConstructor, Parameter, registry::NodeType
    }
};

pub const ID: Uuid                = uuid!("dbd09c06-813e-4a66-9d96-0ec64ccf1893");
pub const INPUT_BASE: Uuid        = uuid!("237868f0-dc98-49d4-b18f-0dee542e054e");
pub const OUTPUT: Uuid        = uuid!("5e88a923-e8a5-47ba-a6b3-7e2535d9184f");
pub const COUNT_PARAM: Uuid   = uuid!("56040062-28bc-45f5-b725-0dde9dcb01a4");

/// Joins several input ports side by side into one output port, in input port order.
///
/// Fields:
/// * widths: The width of every input port, in input port order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CombineNode {
    widths: Vec<usize>
}

inventory::submit! { NodeType::of::<CombineNode>(ID, "Combine") }

/// The ID of input port `index`, counting from 0.
pub fn input_port(index: usize) -> Uuid {
    Uuid::from_u128(INPUT_BASE.as_u128().wrapping_add(index as u128))
}

impl GraphNodeType for CombineNode {
    fn type_id() -> Uuid { ID }
}

impl ModelNodeConstructor for CombineNode {
    /// How many input ports to join.
    fn available_params(_params: &HashMap<Uuid, DataStorage>) -> HashMap<Uuid, Parameter> {
        [(COUNT_PARAM, Parameter::new("Inputs".to_string(), DataStorage::Integer(2)))].into_iter().collect()
    }

    /// `count` input ports, each as wide as whatever feeds it.
    fn inputs(params: &HashMap<Uuid, DataStorage>) -> anyhow::Result<HashMap<Uuid, AvailableInput>> {
        let DataStorage::Integer(count) = params.get(&COUNT_PARAM).context("Missing inputs param")?
            else { anyhow::bail!("Inputs parameter invalid type") };
        anyhow::ensure!(*count >= 1, "Inputs must be 1 or greater");

        Ok((0 .. *count as usize)
            .map(|index| (input_port(index), AvailableInput::new(format!("Input {}", index + 1), InputSize::Inherited)))
            .collect())
    }

    /// One output port, as wide as every input port together.
    fn outputs(params: &HashMap<Uuid, DataStorage>, prev_layer_sizes: &HashMap<Uuid, usize>) -> anyhow::Result<HashMap<Uuid, AvailableOutput>> {
        let width = Self::inputs(params)?
            .keys()
            .map(|port| prev_layer_sizes
                .get(port)
                .context("Input size missing"))
            .sum::<anyhow::Result<usize>>()?;
        Ok([(OUTPUT, AvailableOutput::new("Output".to_string(), width))].into_iter().collect())
    }

    /// Records the width of every input port.
    fn new(_sample_data: &DataSheet, params: &HashMap<Uuid, DataStorage>, prev_layer_sizes: &HashMap<Uuid, usize>) -> anyhow::Result<Self> {
        let count = Self::inputs(params)?.len();
        let widths = (0 .. count)
            .map(|index| prev_layer_sizes
                .get(&input_port(index))
                .copied()
                .context("Input size missing"))
            .collect::<anyhow::Result<_>>()?;
        Ok(Self { widths })
    }
}

impl GraphNodeTypeId for CombineNode {
    fn get_type_id(&self) -> Uuid { ID }
}

#[typetag::serde(name = "Combine")]
impl ModelNode for CombineNode {
    /// Joins the input ports side by side in input port order.
    fn forward(&self, inputs: &HashMap<Uuid, ArrayView2<f32>>) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let views = (0 .. self.widths.len())
            .map(|index| inputs
                .get(&input_port(index))
                .copied()
                .with_context(|| format!("Missing input {}", index + 1)))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let joined = ndarray::concatenate(Axis(1), &views)
            .context("Combine inputs have different row counts")?;
        Ok([(OUTPUT, joined)].into_iter().collect())
    }

    /// Splits the output gradient back into each input port's columns.
    fn backward(
        &mut self,
        _inputs: &HashMap<Uuid, ArrayView2<f32>>,
        _outputs: &HashMap<Uuid, ArrayView2<f32>>,
        output_gradient: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let gradient = output_gradient.get(&OUTPUT).context("Missing output gradients")?;

        let mut offset = 0;
        let mut input_gradients = HashMap::default();
        for (index, width) in self.widths.iter().enumerate() {
            input_gradients.insert(input_port(index), gradient.slice(s![.., offset .. offset + width]).to_owned());
            offset += width;
        }
        Ok(input_gradients)
    }

    fn clone_box(&self) -> Box<dyn ModelNode> {
        Box::new(self.clone())
    }
}
