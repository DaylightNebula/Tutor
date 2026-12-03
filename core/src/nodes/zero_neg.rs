use ahash::HashMap;
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{
    data::DataSheet,
    layers::{Layer, zero_neg::ZeroNegative},
    nodes::{
        AvailableInput, AvailableOutput, AvailableParam, INPUT_PORT, InputSize, ModelNode, ModelNodeConstructor,
        OUTPUT_PORT, Params, PortSizes, port, registry::NodeType, single_port
    }
};

/// Replaces every negative input with 0 (ReLU), run by a [`ZeroNegative`] layer.
///
/// Fields:
/// * width: The width of the input port, and so of the output port.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZeroNegativeNode {
    width: usize
}

inventory::submit! { NodeType::of::<ZeroNegativeNode>("ZeroNegative", "Zero Negative (ReLU)") }

impl ModelNodeConstructor for ZeroNegativeNode {

    /// No settings.
    fn available_params() -> HashMap<&'static str, AvailableParam> {
        HashMap::default()
    }

    /// One input port, as wide as whatever feeds it.
    fn inputs(_params: &Params) -> anyhow::Result<HashMap<&'static str, AvailableInput>> {
        Ok(single_port(INPUT_PORT, AvailableInput::new("Input".to_string(), InputSize::Inherited)))
    }

    /// One output port, as wide as the input port.
    fn outputs(_params: &Params, prev_layer_sizes: &PortSizes) -> anyhow::Result<HashMap<&'static str, AvailableOutput>> {
        let width = *port(prev_layer_sizes, INPUT_PORT)?;
        Ok(single_port(OUTPUT_PORT, AvailableOutput::new("Output".to_string(), width)))
    }

    /// Records the input port's width, there is nothing else to prepare.
    fn new(_sample_data: &DataSheet, _params: &Params, prev_layer_sizes: &PortSizes) -> anyhow::Result<Self> {
        Ok(Self { width: *port(prev_layer_sizes, INPUT_PORT)? })
    }
}

#[typetag::serde(name = "ZeroNegative")]
impl ModelNode for ZeroNegativeNode {

    /// Replaces every negative value of the input port with 0.
    fn forward(&self, inputs: &HashMap<&'static str, ArrayView2<f32>>) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        Ok(single_port(OUTPUT_PORT, ZeroNegative.transform(*port(inputs, INPUT_PORT)?)?))
    }

    /// Passes back the gradient of every positive input and 0 for every other.
    fn backward(
        &mut self,
        inputs: &HashMap<&'static str, ArrayView2<f32>>,
        outputs: &HashMap<&'static str, ArrayView2<f32>>,
        output_gradient: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        let input_gradient = ZeroNegative.back_propagate(
            *port(inputs, INPUT_PORT)?,
            *port(outputs, OUTPUT_PORT)?,
            *port(output_gradient, OUTPUT_PORT)?
        )?;
        Ok(single_port(INPUT_PORT, input_gradient))
    }

    /// As wide as the input port.
    fn output_sizes(&self) -> PortSizes {
        single_port(OUTPUT_PORT, self.width)
    }
}
