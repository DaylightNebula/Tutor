use ahash::HashMap;
use anyhow::Context;
use ndarray::{Array2, ArrayView2, Zip};
use serde::{Deserialize, Serialize};

use crate::{
    data::DataSheet, graph::{GraphNodeTypeId, GraphNodeType}, nodes::{
        AvailableInput, AvailableOutput, InputSize, ModelNode, ModelNodeConstructor, Parameter, Params, registry::NodeType
    }
};

const NAME: &'static str = "ZeroNegative";
const INPUT: &'static str = "zero_negative_input";
const OUTPUT: &'static str = "zero_negative_output";

/// Replaces every negative input with 0 (ReLU), run by a [`ZeroNegative`] layer.
///
/// Fields:
/// * width: The width of the input port, and so of the output port.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZeroNegativeNode {
    width: usize
}

inventory::submit! { NodeType::of::<ZeroNegativeNode>("ZeroNegative", "Zero Negative (ReLU)") }

impl GraphNodeType for ZeroNegativeNode {
    fn type_id() -> &'static str { NAME }
}

impl ModelNodeConstructor for ZeroNegativeNode {
    /// No settings.
    fn available_params() -> HashMap<&'static str, Parameter> {
        HashMap::default()
    }

    /// One input port, as wide as whatever feeds it.
    fn inputs(_params: &Params) -> anyhow::Result<HashMap<&'static str, AvailableInput>> {
        Ok([(INPUT, AvailableInput::new("Input".to_string(), InputSize::Inherited))].into_iter().collect())
    }

    /// One output port, as wide as the input port.
    fn outputs(_params: &Params, prev_layer_sizes: &HashMap<&'static str, usize>) -> anyhow::Result<HashMap<&'static str, AvailableOutput>> {
        let width = *prev_layer_sizes.get(INPUT).context("No input provided")?;
        Ok([(OUTPUT, AvailableOutput::new("Output".to_string(), width))].into_iter().collect())
    }

    /// Records the input port's width, there is nothing else to prepare.
    fn new(_sample_data: &DataSheet, _params: &Params, prev_layer_sizes: &HashMap<&'static str, usize>) -> anyhow::Result<Self> {
        let width = *prev_layer_sizes.get(INPUT).context("No input provided")?;
        Ok(Self { width })
    }
}

impl GraphNodeTypeId for ZeroNegativeNode {
    fn get_type_id(&self) -> &'static str { NAME }
}

#[typetag::serde(name = "ZeroNegative")]
impl ModelNode for ZeroNegativeNode {
    /// Replaces every negative value of the input port with 0.
    fn forward(&self, inputs: &HashMap<&'static str, ArrayView2<f32>>) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        let transformed = inputs.get(INPUT)
            .context("context")?
            .mapv(|x| x.max(0.0));

        Ok([(OUTPUT, transformed)].into_iter().collect())
    }

    /// Passes back the gradient of every positive input and 0 for every other.
    fn backward(
        &mut self,
        inputs: &HashMap<&'static str, ArrayView2<f32>>,
        _outputs: &HashMap<&'static str, ArrayView2<f32>>,
        output_gradient: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        let mut input_gradient = output_gradient.get(OUTPUT)
            .context("No previous outputs")?
            .to_owned();
        let inputs = inputs.get(INPUT)
            .context("No inputs provided")?;
        Zip::from(&mut input_gradient)
            .and(inputs)
            .for_each(|gradient, &x| if x <= 0.0 { *gradient = 0.0 });

        Ok([(INPUT, input_gradient)].into_iter().collect())
    }
}
