use ahash::HashMap;
use anyhow::Context;
use derive_more::Constructor;
use getset::{CopyGetters, Getters};
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};
use uuid::{Uuid, uuid};

use crate::{
    data::{DataConverter, DataSheet, DataStorage, DataType}, graph::{GraphNodeType, GraphNodeTypeId}, nodes::{
        AvailableInput, AvailableOutput, InputSize, ModelNode, ModelNodeBuilder, ModelNodeDesign, Parameter, output_node::OutputNode, registry::NodeType
    }
};

const ID: Uuid                = uuid!("01a24e66-6552-71ee-b803-ce735b0f63b4");
const INPUT: Uuid             = uuid!("7141749d-ad9b-43ba-937c-b5f5952d4c59");
const OUTPUT: Uuid            = uuid!("5d6b0c3e-8f2a-4e71-9a4c-2b7e1f9d3a68");
const COLUMN_PARAM: Uuid      = uuid!("149d22d7-fbfc-4ff3-9ce1-e4989e2d9b68");
const DATA_TYPE_PARAM: Uuid   = uuid!("32338875-5262-4d81-af05-ce9951e37544");

const DATA_TYPES: [(DataType, &str); 4] = [
    (DataType::Decimal, "Decimal"),
    (DataType::Integer, "Integer"),
    (DataType::Enum, "Enum"),
    (DataType::ColorHex, "ColorHex")
];

/// Takes some input and provides it as an output of the given name and type
/// from the given input.
#[derive(Constructor, Getters, CopyGetters, Debug, Clone, Serialize, Deserialize)]
pub struct Output {
    #[getset(get = "pub")]
    name: String,
    #[getset(get_copy = "pub")]
    data_type: DataType,
    #[getset(get_copy = "pub")]
    input: (Uuid, Uuid)
}

impl Output {
    pub fn output() -> Uuid { OUTPUT }
}

#[typetag::serde]
impl ModelNodeBuilder for Output {
    fn clone_box(&self) -> Box<dyn ModelNodeBuilder> { Box::new(self.clone()) }
    fn inputs(&self) -> Vec<(Uuid, (Uuid, Uuid))> { vec![(INPUT, self.input())] }

    fn build(
        &self,
        sample_data: &DataSheet,
        _input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Box<dyn ModelNode>> {
        let column_idx = sample_data.column_idx(self.name().clone())
            .context("Failed to find column index for input cell")?;
        let sample_data: Vec<DataStorage> = sample_data.iter()
            .map(|a| a[column_idx].clone())
            .collect();
        let converter = self.data_type().input_converter(&sample_data)?;

        Ok(Box::new(OutputColumnNode { column_name: self.name().clone(), converter }))
    }
}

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

inventory::submit! { NodeType::of::<OutputColumnNode>(ID, "Output Cell") }

impl GraphNodeType for OutputColumnNode {
    fn type_id() -> Uuid { ID }
}

impl ModelNodeDesign for OutputColumnNode {    /// The name and data type of the column to predict.
    fn available_params(_params: &HashMap<Uuid, DataStorage>) -> HashMap<Uuid, Parameter> {
        [
            (COLUMN_PARAM, Parameter::new("Column".to_string(), DataStorage::Enum(String::new()))),
            (DATA_TYPE_PARAM, Parameter::new("Data Type".to_string(), DataStorage::Enum("Decimal".into()))
                .with_choices(DATA_TYPES.map(|(_, name)| name.to_string()).to_vec()))
        ].into_iter().collect()
    }

    /// One input port of raw scores, as wide as whatever feeds it.
    fn inputs(_params: &HashMap<Uuid, DataStorage>) -> anyhow::Result<HashMap<Uuid, AvailableInput>> {
        Ok([(INPUT, AvailableInput::new("Scores".to_string(), InputSize::Inherited))].into_iter().collect())
    }

    /// One output port of predictions, as wide as the input port.
    fn outputs(
        _params: &HashMap<Uuid, DataStorage>,
        inputs_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<HashMap<Uuid, AvailableOutput>> {
        let width = *inputs_layer_sizes.get(&INPUT).context("No input provided")?;
        Ok([(OUTPUT, AvailableOutput::new("Predictions".to_string(), width))].into_iter().collect())
    }

    /// Fits a converter to the named output column of `sample_data`, failing if the input port
    /// does not give one score per enum option, or one for a numeric column.
    fn new(
        sample_data: &DataSheet,
        params: &HashMap<Uuid, DataStorage>,
        _input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Self> {
        let DataStorage::Enum(name) = params.get(&COLUMN_PARAM).context("Column Name Param Missing")?
            else { anyhow::bail!("the {COLUMN_PARAM} param must be a column name") };
        let DataStorage::Enum(data_type) = params.get(&DATA_TYPE_PARAM).context("Data Type Param Missing")?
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
    fn get_type_id(&self) -> Uuid { ID }
}

#[typetag::serde(name = "OutputColumn")]
impl ModelNode for OutputColumnNode {
    /// Applies a softmax to the scores of an enum column, numeric scores pass through.
    fn forward(&self, inputs: &HashMap<Uuid, ArrayView2<f32>>) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let scores = inputs.get(&INPUT).context("No input provided for output forward pass")?;
        let predictions = match self.converter {

            // softmax each row, shifted by the row's max so large scores cannot overflow
            DataConverter::Enum { .. } => {
                let mut predictions = scores.to_owned();
                for mut row in predictions.rows_mut() {
                    let max = row.fold(f32::NEG_INFINITY, |max, score| max.max(*score));
                    row.mapv_inplace(|score| (score - max).exp());
                    let total = row.sum();
                    row /= total;
                }
                predictions
            }
            _ => scores.to_owned()
        };
        Ok([(OUTPUT, predictions)].into_iter().collect())
    }

    /// Passes the gradient back unchanged.  For enum columns the gradient given is
    /// `softmax - target`, which is already the cross-entropy gradient of the raw scores.
    fn backward(
        &mut self,
        _inputs: &HashMap<Uuid, ArrayView2<f32>>,
        _outputs: &HashMap<Uuid, ArrayView2<f32>>,
        output_gradient: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let input_gradients = output_gradient.get(&OUTPUT)
            .context("No output provided for output backward pass")?
            .to_owned();
        Ok([(INPUT, input_gradients)].into_iter().collect())
    }

    fn clone_box(&self) -> Box<dyn ModelNode> {
        Box::new(self.clone())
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
