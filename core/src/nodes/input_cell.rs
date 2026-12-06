use ahash::HashMap;
use anyhow::Context;
use getset::{CopyGetters, Getters};
use ndarray::{Array1, Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{
    data::{DataConverter, DataSheet, DataStorage, DataType}, graph::{GraphNodeTypeId, GraphNodeType}, nodes::{
        AvailableInput, AvailableOutput, ModelNode, ModelNodeConstructor, Parameter, Params, inputs::InputNode, registry::NodeType
    }
};

const NAME: &str = "InputCell";
const COLUMN_PARAM: &str = "column";
const OUTPUT: &str = "input_cell_output";
const DATA_TYPE_PARAM: &str = "data_type";

const DATA_TYPES: [(DataType, &str); 4] = [
    (DataType::Decimal, "Decimal"),
    (DataType::Integer, "Integer"),
    (DataType::Enum, "Enum"),
    (DataType::ColorHex, "ColorHex")
];

/// Starts a graph by encoding one input column of each data sheet row.  Several column nodes
/// feeding one input port are joined side by side in connection order.
///
/// Fields:
/// * layer: An [`InputSchema`] fitted to just this node's column when the node is created.
#[derive(Getters, CopyGetters, Clone, Debug, Serialize, Deserialize)]
pub struct InputColumnNode {
    #[getset(get = "pub")]
    column_name: String,
    #[getset(get = "pub")]
    converter: DataConverter
}

inventory::submit! { NodeType::of::<InputColumnNode>(NAME, "Input Cell") }

impl GraphNodeType for InputColumnNode {
    fn type_id() -> &'static str { NAME }
}

impl ModelNodeConstructor for InputColumnNode {
    /// The name and data type of the column to read.
    fn available_params() -> HashMap<&'static str, Parameter> {
        [
            (COLUMN_PARAM, Parameter::new("Column".to_string(), DataStorage::Enum(String::new()))),
            (DATA_TYPE_PARAM, Parameter::new("Data Type".to_string(), DataStorage::Enum("Decimal".into())))
        ].into_iter().collect()
    }

    /// No input ports, rows are read through `encode_inputs`.
    fn inputs(_params: &Params) -> anyhow::Result<HashMap<&'static str, AvailableInput>> {
        Ok(HashMap::default())
    }

    /// One output port.  Its width depends on the sample data, so it is 0 here and read from
    /// `output_sizes` once the node is created.
    fn outputs(_params: &Params, _prev_layer_sizes: &HashMap<&'static str, usize>) -> anyhow::Result<HashMap<&'static str, AvailableOutput>> {
        Ok([(OUTPUT, AvailableOutput::new("Output".to_string(), 0))].into_iter().collect())
    }

    /// Fits a converter to the named input column of `sample_data`.
    fn new(sample_data: &DataSheet, params: &Params, _prev_layer_sizes: &HashMap<&'static str, usize>) -> anyhow::Result<Self> {
        let DataStorage::Enum(name) = params.get(COLUMN_PARAM).context("Column Name Param Missing")?
            else { anyhow::bail!("the {COLUMN_PARAM} param must be a column name") };
        let DataStorage::Enum(data_type) = params.get(DATA_TYPE_PARAM).context("Data Type Param Missing")?
            else { anyhow::bail!("the {DATA_TYPE_PARAM} param must be a data type name") };

        let data_type = DATA_TYPES.iter()
            .find(|(_, type_name)| *type_name == data_type)
            .map(|(data_type, _)| *data_type)
            .with_context(|| {
                let names = DATA_TYPES
                    .map(|(_, type_name)| type_name)
                    .join(", ");
                format!("\"{name}\" is not a data type, use one of {names}")
            })?;

        let column_idx = sample_data.column_idx(name)
            .context("Failed to find column index for input cell")?;
        let sample_data: Vec<DataStorage> = sample_data.iter()
            .map(|a| a[column_idx].clone())
            .collect();
        let converter = data_type.input_converter(&sample_data)?;

        Ok(Self { column_name: name.to_string(), converter })
    }
}

impl GraphNodeTypeId for InputColumnNode {
    fn get_type_id(&self) -> &'static str { NAME }
}

#[typetag::serde(name = "InputColumn")]
impl ModelNode for InputColumnNode {
    /// Always fails, input nodes start a pass through `encode_inputs` instead.
    fn forward(&self, _inputs: &HashMap<&'static str, ArrayView2<f32>>) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        anyhow::bail!("InputColumn nodes read data sheet rows through encode_inputs, not forward")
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

    fn as_input_node(&self) -> Option<&dyn InputNode> { Some(self) }
}

impl InputNode for InputColumnNode {
    fn input_name(&self) -> &str { &self.column_name }

    fn encode_inputs(&self, storage: &DataStorage) -> anyhow::Result<Array1<f32>> {
        let width = self.converter.num_weights();
        let mut encoded = Vec::with_capacity(width);
        self.converter.encode(storage, &mut encoded)?;
        Ok(Array1::from_vec(encoded))
    }
}
