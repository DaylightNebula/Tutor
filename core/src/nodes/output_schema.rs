use ahash::HashMap;
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{
    data::{DataSheet, DataStorage},
    layers::{Layer, output_schema::OutputSchema},
    model::ColumnScore,
    nodes::{
        AvailableInput, AvailableOutput, AvailableParam, INPUT_PORT, InputSize, ModelNode, ModelNodeConstructor,
        OUTPUT_PORT, Params, PortSizes, outputs::OutputNode, port, registry::NodeType, single_port
    }
};

/// Ends a graph by turning raw scores into predictions for every output column with an
/// [`OutputSchema`].
///
/// Fields:
/// * layer: The schema, fitted to the sample data when the node is created.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OutputSchemaNode {
    layer: OutputSchema
}

inventory::submit! { NodeType::of::<OutputSchemaNode>("OutputSchema", "Output Schema") }

impl ModelNodeConstructor for OutputSchemaNode {

    /// No settings, the columns come from the sample data.
    fn available_params() -> HashMap<&'static str, AvailableParam> {
        HashMap::default()
    }

    /// One input port of raw scores, as wide as whatever feeds it.
    fn inputs(_params: &Params) -> anyhow::Result<HashMap<&'static str, AvailableInput>> {
        Ok(single_port(INPUT_PORT, AvailableInput::new("Scores".to_string(), InputSize::Inherited)))
    }

    /// One output port, as wide as the input port.
    fn outputs(_params: &Params, prev_layer_sizes: &PortSizes) -> anyhow::Result<HashMap<&'static str, AvailableOutput>> {
        let width = *port(prev_layer_sizes, INPUT_PORT)?;
        Ok(single_port(OUTPUT_PORT, AvailableOutput::new("Predictions".to_string(), width)))
    }

    /// Fits the schema to every output column of `sample_data`, failing if the input port does
    /// not give one score per enum option and numeric column.
    fn new(sample_data: &DataSheet, _params: &Params, prev_layer_sizes: &PortSizes) -> anyhow::Result<Self> {
        let mut layer = OutputSchema::new();
        layer.prepare_train(sample_data, *port(prev_layer_sizes, INPUT_PORT)?)?;
        Ok(Self { layer })
    }
}

#[typetag::serde(name = "OutputSchema")]
impl ModelNode for OutputSchemaNode {

    /// Applies a softmax to the scores of each enum output column.
    fn forward(&self, inputs: &HashMap<&'static str, ArrayView2<f32>>) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        Ok(single_port(OUTPUT_PORT, self.layer.transform(*port(inputs, INPUT_PORT)?)?))
    }

    /// Passes the gradients from `output_loss` back unchanged.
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

    /// One score per enum option and numeric output column.
    fn output_sizes(&self) -> PortSizes {
        single_port(OUTPUT_PORT, self.layer.output_size(0))
    }

    fn as_output_node(&self) -> Option<&dyn OutputNode> { Some(self) }
}

impl OutputNode for OutputSchemaNode {

    /// Encodes the expected value of every output column of each row.
    fn encode_targets(&self, rows: &[&[DataStorage]]) -> anyhow::Result<Array2<f32>> {
        self.layer.encode_targets(rows)
    }

    /// Loss of the output port against `targets`, with the gradient given for the output port.
    fn output_loss(
        &self,
        outputs: &HashMap<&'static str, ArrayView2<f32>>,
        targets: ArrayView2<f32>
    ) -> anyhow::Result<(f32, HashMap<&'static str, Array2<f32>>)> {
        let (loss, gradient) = self.layer.output_loss(*port(outputs, OUTPUT_PORT)?, targets)?;
        Ok((loss, single_port(OUTPUT_PORT, gradient)))
    }

    /// Accuracy or mean absolute error of each output column.
    fn evaluate(
        &self,
        outputs: &HashMap<&'static str, ArrayView2<f32>>,
        targets: ArrayView2<f32>
    ) -> anyhow::Result<Vec<ColumnScore>> {
        self.layer.evaluate(*port(outputs, OUTPUT_PORT)?, targets)
    }

    /// Reads the output port back into data sheet values.
    fn decode_outputs(
        &self,
        outputs: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<Vec<Vec<(usize, DataStorage)>>> {
        self.layer.decode_outputs(*port(outputs, OUTPUT_PORT)?)
    }
}
