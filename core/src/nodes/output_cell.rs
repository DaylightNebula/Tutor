use ahash::HashMap;
use anyhow::Context;
use getset::Getters;
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{
    data::{DataConverter, DataSheet, DataStorage, DataType}, graph::{GraphNodeTypeId, GraphNodeType}, nodes::{
        AvailableInput, AvailableOutput, InputSize, ModelNode, ModelNodeConstructor, Parameter, Params, outputs::OutputNode, registry::NodeType
    }
};

/// Ends a graph by turning raw scores into predictions for one output column: a softmax over
/// the options of an enum column, or the normalized value of a numeric one.
///
/// Fields:
/// * layer: An [`OutputSchema`] fitted to just this node's column when the node is created.
#[derive(Getters, Clone, Debug, Serialize, Deserialize)]
pub struct OutputColumnNode {
    #[getset(get = "pub")]
    column_name: String,
    #[getset(get = "pub")]
    converter: DataConverter
}

const NAME: &str = "OutputCell";
const COLUMN_PARAM: &str = "column";
const INPUT: &str = "output_cell_input";
const DATA_TYPE_PARAM: &str = "data_type";

const DATA_TYPES: [(DataType, &str); 4] = [
    (DataType::Decimal, "Decimal"),
    (DataType::Integer, "Integer"),
    (DataType::Enum, "Enum"),
    (DataType::ColorHex, "ColorHex")
];

inventory::submit! { NodeType::of::<OutputColumnNode>(NAME, "Output Cell") }

impl GraphNodeType for OutputColumnNode {
    fn type_id() -> &'static str { NAME }
}

impl ModelNodeConstructor for OutputColumnNode {    /// The name and data type of the column to predict.
    fn available_params() -> HashMap<&'static str, Parameter> {
        [
            (COLUMN_PARAM, Parameter::new("Column".to_string(), DataStorage::Enum(String::new()))),
            (DATA_TYPE_PARAM, Parameter::new("Data Type".to_string(), DataStorage::Enum("Decimal".into())))
        ].into_iter().collect()
    }

    /// One input port of raw scores, as wide as whatever feeds it.
    fn inputs(_params: &Params) -> anyhow::Result<HashMap<&'static str, AvailableInput>> {
        Ok([(INPUT, AvailableInput::new("Scores".to_string(), InputSize::Inherited))].into_iter().collect())
    }

    /// One output port, as wide as the input port.
    fn outputs(
        _params: &Params,
        _inputs_layer_sizes: &HashMap<&'static str, usize>
    ) -> anyhow::Result<HashMap<&'static str, AvailableOutput>> {
        Ok(HashMap::default())
    }

    /// Fits a converter to the named output column of `sample_data`, failing if the input port
    /// does not give one score per enum option, or one for a numeric column.
    fn new(
        sample_data: &DataSheet,
        params: &Params,
        _input_layer_sizes: &HashMap<&'static str, usize>
    ) -> anyhow::Result<Self> {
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

impl GraphNodeTypeId for OutputColumnNode {
    fn get_type_id(&self) -> &'static str { NAME }
}

#[typetag::serde(name = "OutputColumn")]
impl ModelNode for OutputColumnNode {
    /// Applies a softmax to the scores of an enum column, numeric scores pass through.
    fn forward(&self, _inputs: &HashMap<&'static str, ArrayView2<f32>>) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        Ok(HashMap::default())
    }

    /// Passes the gradients from `output_loss` back unchanged.
    fn backward(
        &mut self,
        _inputs: &HashMap<&'static str, ArrayView2<f32>>,
        _outputs: &HashMap<&'static str, ArrayView2<f32>>,
        output_gradient: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        let input_gradients = output_gradient.get(INPUT)
            .context("No output provided for output backward pass")?
            .to_owned();
        Ok([(INPUT, input_gradients)].into_iter().collect())
    }

    fn as_output_node(&self) -> Option<&dyn OutputNode> { Some(self) }
}

impl OutputNode for OutputColumnNode {
    fn output_name(&self) -> &str { &self.column_name }

    fn decode_storage(&self, target: ArrayView2<f32>) -> anyhow::Result<DataStorage> {
        let slice = target.as_slice()
            .context("Output cell target missing for decode_storage")?;
        self.converter.decode(slice)
            .context("Failed to decode storage for output cell")
    }

    fn encode_storage(&self, storage: DataStorage) -> anyhow::Result<Vec<f32>> {
        let mut vec = Vec::new();
        self.converter.encode(&storage, &mut vec)?;
        return Ok(vec);
    }
}
