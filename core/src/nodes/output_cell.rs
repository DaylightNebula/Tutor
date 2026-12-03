use ahash::HashMap;
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{
    data::{DataSheet, DataStorage, Role},
    layers::{Layer, output_schema::OutputSchema},
    model::ColumnScore,
    nodes::{
        AvailableInput, AvailableOutput, AvailableParam, INPUT_PORT, InputSize, ModelNode, ModelNodeConstructor,
        OUTPUT_PORT, Params, PortSizes,
        input_cell::{column_params, fit_column},
        outputs::OutputNode, port, registry::NodeType, single_port
    }
};

/// Ends a graph by turning raw scores into predictions for one output column: a softmax over
/// the options of an enum column, or the normalized value of a numeric one.
///
/// Fields:
/// * layer: An [`OutputSchema`] fitted to just this node's column when the node is created.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OutputColumnNode {
    layer: OutputSchema
}

/// Stable ID of the output column node type.
pub const OUTPUT_COLUMN: &str = "OutputColumn";

inventory::submit! { NodeType::of::<OutputColumnNode>(OUTPUT_COLUMN, "Output Column") }

impl ModelNodeConstructor for OutputColumnNode {

    /// The name and data type of the column to predict.
    fn available_params() -> HashMap<&'static str, AvailableParam> {
        column_params()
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

    /// Fits a converter to the named output column of `sample_data`, failing if the input port
    /// does not give one score per enum option, or one for a numeric column.
    fn new(sample_data: &DataSheet, params: &Params, prev_layer_sizes: &PortSizes) -> anyhow::Result<Self> {
        let column = fit_column(sample_data, params, Role::Output)?;
        let (name, width) = (column.name().clone(), column.converter().num_weights());
        let fed = *port(prev_layer_sizes, INPUT_PORT)?;
        anyhow::ensure!(width == fed, "column \"{name}\" needs {width} scores but is fed {fed}");
        Ok(Self { layer: OutputSchema::with_columns(vec![column]) })
    }
}

#[typetag::serde(name = "OutputColumn")]
impl ModelNode for OutputColumnNode {

    /// Applies a softmax to the scores of an enum column, numeric scores pass through.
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

    /// One score per enum option, or one for a numeric column.
    fn output_sizes(&self) -> PortSizes {
        single_port(OUTPUT_PORT, self.layer.output_size(0))
    }

    fn as_output_node(&self) -> Option<&dyn OutputNode> { Some(self) }
}

impl OutputNode for OutputColumnNode {

    /// Encodes the expected value of the column of each row.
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

    /// Accuracy of an enum column or mean absolute error of a numeric one.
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
