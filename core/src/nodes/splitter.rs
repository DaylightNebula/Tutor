use ahash::HashMap;
use anyhow::Context;
use derive_more::Constructor;
use getset::{CopyGetters, Getters};
use ndarray::{Array2, ArrayView2, Axis, s};
use serde::{Deserialize, Serialize};
use uuid::{Uuid, uuid};

use crate::{
    data::{DataSheet, DataStorage, DataType}, graph::{GraphNodeType, GraphNodeTypeId}, nodes::{
        AvailableInput, AvailableOutput, InputSize, ModelNode, ModelNodeBuilder, ModelNodeDesign, Parameter, registry::NodeType
    }
};

const ID: Uuid                    = uuid!("fa1a6981-512a-4e9e-ba2a-fe4f17f9edac");
const OUTPUT_BASE: Uuid           = uuid!("8c8d76c1-9f98-4f9e-abce-ec4e89bf9643");
const COLUMN_PARAM_BASE: Uuid     = uuid!("a132bce5-fffa-442d-a9ba-f463f23cf8dc");
const DATA_TYPE_PARAM_BASE: Uuid  = uuid!("1a792aba-0312-4ce1-95bd-fc31866303dc");
const INPUT: Uuid             = uuid!("433e4c8c-0353-4792-b08c-1748ba8a56a7");
const COUNT_PARAM: Uuid       = uuid!("82bc1946-818c-46f7-978a-0790b3ff40d5");

const DATA_TYPES: [(DataType, &str); 6] = [
    (DataType::Decimal, "Decimal"),
    (DataType::Integer, "Integer"),
    (DataType::Enum, "Enum"),
    (DataType::ColorHex, "ColorHex"),
    (DataType::Image, "Image"),
    (DataType::Text { vocab_size: 20_000, max_len: 512 }, "Text")
];

/// Builds a [`SplitterNode`] cutting its input into one slice per output column.
///
/// Fields:
/// * outputs: The column and data type each output port is sized for, in output port order.
/// * input: The node and output port feeding the input port.
#[derive(Constructor, Getters, CopyGetters, Debug, Clone, Serialize, Deserialize)]
pub struct Splitter {
    #[getset(get = "pub")]
    outputs: Vec<(String, DataType)>,
    #[getset(get_copy = "pub")]
    input: (Uuid, Uuid)
}

impl Splitter {
    pub fn output(idx: usize) -> Uuid { output_port(idx) }
}

#[typetag::serde]
impl ModelNodeBuilder for Splitter {
    fn clone_box(&self) -> Box<dyn ModelNodeBuilder> { Box::new(self.clone()) }
    fn inputs(&self) -> Vec<(Uuid, (Uuid, Uuid))> { vec![(INPUT, self.input())] }

    fn build(
        &self,
        sample_data: &DataSheet,
        input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Box<dyn ModelNode>> {
        anyhow::ensure!(!self.outputs.is_empty(), "Outputs must be 1 or greater");

        // size every output by its data type, fitting enums and images to the sample data
        let mut widths = Vec::with_capacity(self.outputs.len());
        for (column, data_type) in &self.outputs {
            let width = match data_type {
                DataType::Decimal | DataType::Integer => 1,
                DataType::ColorHex => 4,
                DataType::Text { max_len, .. } => 2 * max_len,
                DataType::Enum | DataType::Image => fitted_width(sample_data, column, *data_type)?
            };
            widths.push(width);
        }

        let input_width = *input_layer_sizes.get(&INPUT).context("Input size missing")?;
        let total: usize = widths.iter().sum();
        anyhow::ensure!(total == input_width, "Splitter outputs take width {total}, but the input is width {input_width}");
        Ok(Box::new(SplitterNode { widths }))
    }
}

/// Cuts its input port into consecutive slices, one per output port, each as wide as its data
/// type encodes to: 1 for numbers, 4 for colors, twice the default max length for text, and for
/// enums and images, whatever their converter takes once fitted to the output's column in the
/// sample data.
///
/// Fields:
/// * widths: The width of every output port, in output port order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitterNode {
    widths: Vec<usize>
}

inventory::submit! { NodeType::of::<SplitterNode>(ID, "Splitter") }

impl GraphNodeType for SplitterNode {
    fn type_id() -> Uuid { ID }
}

impl ModelNodeDesign for SplitterNode {
    /// How many output ports to cut the input into, and the column and data type of each output.
    fn available_params(params: &HashMap<Uuid, DataStorage>) -> HashMap<Uuid, Parameter> {
        let count = match params.get(&COUNT_PARAM) {
            Some(DataStorage::Integer(count)) => (*count).max(0) as usize,
            _ => 2
        };
        let data_types: Vec<String> = DATA_TYPES
            .map(|(_, name)| name.to_string())
            .to_vec();

        let mut available: HashMap<Uuid, Parameter> = [(COUNT_PARAM, Parameter::new("Outputs".to_string(), DataStorage::Integer(2)))]
            .into_iter()
            .collect();
        for index in 0 .. count {
            available.insert(column_param(index), Parameter::new(format!("Output {} Column", index + 1), DataStorage::Enum(String::new())));
            available.insert(
                data_type_param(index),
                Parameter::new(format!("Output {} Data Type", index + 1), DataStorage::Enum("Decimal".into()))
                    .with_choices(data_types.clone())
            );
        }
        available
    }

    /// One input port, as wide as whatever feeds it.
    fn inputs(_params: &HashMap<Uuid, DataStorage>) -> anyhow::Result<HashMap<Uuid, AvailableInput>> {
        Ok([(INPUT, AvailableInput::new("Input".to_string(), InputSize::Inherited))].into_iter().collect())
    }

    /// `count` output ports sized by their data type.  Enum and image outputs are 0 here, their
    /// widths are only known from the sample data once the node is created.
    fn outputs(params: &HashMap<Uuid, DataStorage>, _prev_layer_sizes: &HashMap<Uuid, usize>) -> anyhow::Result<HashMap<Uuid, AvailableOutput>> {
        let DataStorage::Integer(count) = params.get(&COUNT_PARAM).context("Missing outputs param")?
            else { anyhow::bail!("Outputs parameter invalid type") };
        anyhow::ensure!(*count >= 1, "Outputs must be 1 or greater");

        let mut outputs = HashMap::default();
        for index in 0 .. *count as usize {
            let width = match output_data_type(params, index)? {
                DataType::Decimal | DataType::Integer => 1,
                DataType::ColorHex => 4,
                DataType::Text { max_len, .. } => 2 * max_len,
                DataType::Enum | DataType::Image => 0
            };
            outputs.insert(output_port(index), AvailableOutput::new(format!("Output {}", index + 1), width));
        }
        Ok(outputs)
    }

    /// Sizes every output, fitting enum and image outputs to the output's column of
    /// `sample_data`, and checks the outputs cover the input port exactly.
    fn new(sample_data: &DataSheet, params: &HashMap<Uuid, DataStorage>, prev_layer_sizes: &HashMap<Uuid, usize>) -> anyhow::Result<Self> {
        let outputs = Self::outputs(params, prev_layer_sizes)?;

        let mut widths = Vec::with_capacity(outputs.len());
        for index in 0 .. outputs.len() {
            let width = match outputs[&output_port(index)].size() {

                // fit the output's data type to its column
                0 => {
                    let DataStorage::Enum(column) = params.get(&column_param(index))
                        .with_context(|| format!("Missing column of output {}", index + 1))?
                        else { anyhow::bail!("Column of output {} must be a column name", index + 1) };
                    fitted_width(sample_data, column, output_data_type(params, index)?)?
                }
                width => *width
            };
            widths.push(width);
        }

        let input_width = *prev_layer_sizes.get(&INPUT).context("Input size missing")?;
        let total: usize = widths.iter().sum();
        anyhow::ensure!(total == input_width, "Splitter outputs take width {total}, but the input is width {input_width}");
        Ok(Self { widths })
    }
}

impl GraphNodeTypeId for SplitterNode {
    fn get_type_id(&self) -> Uuid { ID }
}

#[typetag::serde(name = "Splitter")]
impl ModelNode for SplitterNode {
    /// Cuts the input port into each output port's columns.
    fn forward(&self, inputs: &HashMap<Uuid, ArrayView2<f32>>) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let input = inputs.get(&INPUT).context("Missing inputs")?;

        let mut offset = 0;
        let mut outputs = HashMap::default();
        for (index, width) in self.widths.iter().enumerate() {
            outputs.insert(output_port(index), input.slice(s![.., offset .. offset + width]).to_owned());
            offset += width;
        }
        Ok(outputs)
    }

    /// Joins the output gradients side by side back into the input port's gradient.
    fn backward(
        &mut self,
        _inputs: &HashMap<Uuid, ArrayView2<f32>>,
        _outputs: &HashMap<Uuid, ArrayView2<f32>>,
        output_gradient: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let views = (0 .. self.widths.len())
            .map(|index| output_gradient
                .get(&output_port(index))
                .copied()
                .with_context(|| format!("Missing gradient of output {}", index + 1)))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let joined = ndarray::concatenate(Axis(1), &views)
            .context("Splitter gradients have different row counts")?;
        Ok([(INPUT, joined)].into_iter().collect())
    }

    fn clone_box(&self) -> Box<dyn ModelNode> {
        Box::new(self.clone())
    }
}

/// The ID of output port `index`, counting from 0.
pub fn output_port(index: usize) -> Uuid {
    Uuid::new_v5(&OUTPUT_BASE, &index.to_le_bytes())
}

/// The param naming the column output `index` is for, used to size enum and image outputs.
pub fn column_param(index: usize) -> Uuid {
    Uuid::new_v5(&COLUMN_PARAM_BASE, &index.to_le_bytes())
}

/// The param naming the data type of output `index`, see `input_cell::DATA_TYPES`.
pub fn data_type_param(index: usize) -> Uuid {
    Uuid::new_v5(&DATA_TYPE_PARAM_BASE, &index.to_le_bytes())
}

/// The data type of output `index`, read from its data type param.
fn output_data_type(params: &HashMap<Uuid, DataStorage>, index: usize) -> anyhow::Result<DataType> {
    let DataStorage::Enum(type_name) = params.get(&data_type_param(index))
        .with_context(|| format!("Missing data type of output {}", index + 1))?
        else { anyhow::bail!("Data type of output {} must be a data type name", index + 1) };
    DATA_TYPES
        .iter()
        .find(|(_, name)| name == type_name)
        .map(|(data_type, _)| *data_type)
        .with_context(|| format!("\"{type_name}\" is not a data type"))
}

/// The width a `data_type` converter takes once fitted to `column` of `sample_data`, such as an
/// enum's option count or an image's channel count.
fn fitted_width(sample_data: &DataSheet, column: &str, data_type: DataType) -> anyhow::Result<usize> {
    let column_idx = sample_data
        .column_idx(column)
        .with_context(|| format!("Failed to find column \"{column}\" for splitter output"))?;
    let values: Vec<DataStorage> = sample_data
        .iter()
        .map(|row| row[column_idx].clone())
        .collect();
    Ok(data_type
        .input_converter(&values)?
        .num_weights())
}
