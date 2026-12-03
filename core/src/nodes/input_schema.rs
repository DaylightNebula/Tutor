use ahash::HashMap;
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{
    data::{DataSheet, DataStorage},
    layers::{Layer, input_schema::InputSchema},
    nodes::{
        AvailableInput, AvailableOutput, AvailableParam, ModelNode, ModelNodeConstructor, OUTPUT_PORT, Params,
        PortSizes, inputs::InputNode, registry::NodeType, single_port
    }
};

/// Starts a graph by encoding every input column of a data sheet row with an [`InputSchema`].
///
/// Fields:
/// * layer: The schema, fitted to the sample data when the node is created.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InputSchemaNode {
    layer: InputSchema
}

inventory::submit! { NodeType::of::<InputSchemaNode>("InputSchema", "Input Schema") }

impl ModelNodeConstructor for InputSchemaNode {

    /// No settings, the columns come from the sample data.
    fn available_params() -> HashMap<&'static str, AvailableParam> {
        HashMap::default()
    }

    /// No input ports, rows are read through `encode_inputs`.
    fn inputs(_params: &Params) -> anyhow::Result<HashMap<&'static str, AvailableInput>> {
        Ok(HashMap::default())
    }

    /// One output port.  Its width depends on the sample data, so it is 0 here and read from
    /// `output_sizes` once the node is created.
    fn outputs(_params: &Params, _prev_layer_sizes: &PortSizes) -> anyhow::Result<HashMap<&'static str, AvailableOutput>> {
        Ok(single_port(OUTPUT_PORT, AvailableOutput::new("Output".to_string(), 0)))
    }

    /// Fits the schema to every input column of `sample_data`.
    fn new(sample_data: &DataSheet, _params: &Params, _prev_layer_sizes: &PortSizes) -> anyhow::Result<Self> {
        let mut layer = InputSchema::new();
        layer.prepare_train(sample_data, 0)?;
        Ok(Self { layer })
    }
}

#[typetag::serde(name = "InputSchema")]
impl ModelNode for InputSchemaNode {

    /// Always fails, input nodes start a pass through `encode_inputs` instead.
    fn forward(&self, _inputs: &HashMap<&'static str, ArrayView2<f32>>) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        anyhow::bail!("InputSchema nodes read data sheet rows through encode_inputs, not forward")
    }

    /// Nothing to pass back, the node has no inputs and learns nothing.
    fn backward(
        &mut self,
        _inputs: &HashMap<&'static str, ArrayView2<f32>>,
        _outputs: &HashMap<&'static str, ArrayView2<f32>>,
        _output_gradient: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        Ok(HashMap::default())
    }

    /// The total width of the encoded input columns.
    fn output_sizes(&self) -> PortSizes {
        single_port(OUTPUT_PORT, self.layer.output_size(0))
    }

    fn as_input_node(&self) -> Option<&dyn InputNode> { Some(self) }
}

impl InputNode for InputSchemaNode {

    /// Encodes every input column of each row onto the output port.
    fn encode_inputs(&self, rows: &[&[DataStorage]]) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        Ok(single_port(OUTPUT_PORT, self.layer.encode_inputs(rows)?))
    }
}
