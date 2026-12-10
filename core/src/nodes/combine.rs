use ahash::HashMap;
use anyhow::Context;
use ndarray::{Array2, ArrayView2, Axis, s};
use serde::{Deserialize, Serialize};
use uuid::{Uuid, uuid};

use crate::{
    data::{DataSheet, DataStorage}, graph::{GraphNodeType, GraphNodeTypeId}, nodes::{
        AvailableInput, AvailableOutput, InputSize, ModelNode, ModelNodeBuilder, ModelNodeDesign, Parameter, registry::NodeType
    }
};

const ID: Uuid            = uuid!("dbd09c06-813e-4a66-9d96-0ec64ccf1893");
const INPUT_BASE: Uuid    = uuid!("237868f0-dc98-49d4-b18f-0dee542e054e");
const COUNT_PARAM: Uuid   = uuid!("56040062-28bc-45f5-b725-0dde9dcb01a4");
const OUTPUT: Uuid        = uuid!("5e88a923-e8a5-47ba-a6b3-7e2535d9184f");

/// Combines any amount of inputs into a single output by combing the arrays
/// from each input into a single one, one then the next then its follower
/// and so on.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Combine {
    inputs: Vec<(Uuid, (Uuid, Uuid))>
}

impl Combine {
    /// Create a new Combine from an array slice of pairs containing the
    /// previous nodes ID and its specific output ID.
    pub fn new(inputs: &[(Uuid, Uuid)]) -> Self {
        let inputs = inputs.iter()
            .enumerate()
            .map(|(idx, output)| (input_port(idx), *output))
            .collect();

        Self { inputs }
    }

    /// Create a new empty combine, will produce a array of zeros.
    pub fn empty() -> Self {
        Self::new(&[])
    }

    pub fn input(idx: usize) -> Uuid { input_port(idx) }
    pub fn output() -> Uuid { OUTPUT }
}

#[typetag::serde]
impl ModelNodeBuilder for Combine {
    fn clone_box(&self) -> Box<dyn ModelNodeBuilder> { Box::new(self.clone()) }
    fn inputs(&self) -> Vec<(Uuid, (Uuid, Uuid))> { self.inputs.clone() }

    fn build(
        &self,
        _sample_data: &DataSheet,
        input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Box<dyn ModelNode>> {
        let widths = (0 .. self.inputs.len())
            .map(|index| input_layer_sizes
                .get(&input_port(index))
                .copied()
                .context("Input size missing"))
            .collect::<anyhow::Result<_>>()?;

        Ok(Box::new(CombineNode { widths }))
    }
}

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
    Uuid::new_v5(&INPUT_BASE, &index.to_le_bytes())
}

impl GraphNodeType for CombineNode {
    fn type_id() -> Uuid { ID }
}

impl ModelNodeDesign for CombineNode {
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
