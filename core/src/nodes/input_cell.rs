use ahash::HashMap;
use anyhow::Context;
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{
    data::{DataSheet, DataStorage, DataType, Role},
    layers::{Layer, input_schema::{InputSchema, SchemaColumn}},
    nodes::{
        AvailableInput, AvailableOutput, AvailableParam, ModelNode, ModelNodeConstructor, OUTPUT_PORT, Params,
        PortSizes, inputs::InputNode, port, registry::NodeType, single_port
    }
};

/// Name of the param holding the data sheet column a column node reads or predicts.
pub const COLUMN_PARAM: &str = "column";

/// Name of the param holding the data type of a column node's column, such as `Decimal`.
pub const DATA_TYPE_PARAM: &str = "data_type";

/// Stable ID of the input column node type.
pub const INPUT_COLUMN: &str = "InputColumn";

/// Every data type a column can have, with the name its `data_type` param holds.
pub const DATA_TYPES: [(DataType, &str); 4] = [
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
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InputColumnNode {
    layer: InputSchema
}

inventory::submit! { NodeType::of::<InputColumnNode>(INPUT_COLUMN, "Input Column") }

/// The params of column nodes: `column`, the name of a data sheet column, empty until it is set,
/// and `data_type`, the column's data type, `Decimal` until it is set.
pub(crate) fn column_params() -> HashMap<&'static str, AvailableParam> {
    [
        (COLUMN_PARAM, AvailableParam::new("Column".to_string(), DataStorage::Enum(String::new()))),
        (DATA_TYPE_PARAM, AvailableParam::new("Data Type".to_string(), DataStorage::Enum("Decimal".into())))
    ]
        .into_iter()
        .collect()
}

/// The data type named `name`, one of `DATA_TYPES`.
///
/// # Errors
/// * `name` is not one of `DATA_TYPES`.
pub fn parse_data_type(name: &str) -> anyhow::Result<DataType> {
    DATA_TYPES
        .iter()
        .find(|(_, type_name)| *type_name == name)
        .map(|(data_type, _)| *data_type)
        .with_context(|| {
            let names = DATA_TYPES
                .map(|(_, type_name)| type_name)
                .join(", ");
            format!("\"{name}\" is not a data type, use one of {names}")
        })
}

/// The column name and data type a column node's params hold.
///
/// # Errors
/// * Either param is missing or not text, or the data type is not one of `DATA_TYPES`.
pub fn column_of<'a>(params: &'a HashMap<&'static str, DataStorage>) -> anyhow::Result<(&'a str, DataType)> {
    let DataStorage::Enum(name) = port(params, COLUMN_PARAM)? else {
        anyhow::bail!("the {COLUMN_PARAM} param must be a column name");
    };
    let DataStorage::Enum(data_type) = port(params, DATA_TYPE_PARAM)? else {
        anyhow::bail!("the {DATA_TYPE_PARAM} param must be a data type name");
    };
    Ok((name, parse_data_type(data_type)?))
}

/// The column named by a node's `column` param, with a converter fitted to `sample_data`.
///
/// # Errors
/// * The params are invalid, see `column_of`.
/// * `sample_data` has no column of that name with the given role, or it has another data type.
pub(crate) fn fit_column(sample_data: &DataSheet, params: &Params, role: Role) -> anyhow::Result<SchemaColumn> {
    let (name, data_type) = column_of(params)?;
    if let Some((_, (found, _))) = sample_data.schema().iter().find(|(column, _)| *column == name) {
        anyhow::ensure!(
            *found == data_type,
            "column \"{name}\" holds {found:?} values but the node reads it as {data_type:?}"
        );
    }
    let (kind, converters) = match role {
        Role::Input => ("input", sample_data.build_input_schema()),
        Role::Output => ("output", sample_data.build_output_schema())
    };
    let converter = converters
        .with_context(|| format!("failed to fit the {kind} columns"))?
        .into_iter()
        .find(|(column, _)| column == name)
        .with_context(|| format!("the data has no {kind} column named \"{name}\""))?;

    let mut columns = SchemaColumn::from_converters(sample_data, vec![converter])?;
    columns
        .pop()
        .context("no column was fitted")
}

impl ModelNodeConstructor for InputColumnNode {

    /// The name and data type of the column to read.
    fn available_params() -> HashMap<&'static str, AvailableParam> {
        column_params()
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

    /// Fits a converter to the named input column of `sample_data`.
    fn new(sample_data: &DataSheet, params: &Params, _prev_layer_sizes: &PortSizes) -> anyhow::Result<Self> {
        let column = fit_column(sample_data, params, Role::Input)?;
        Ok(Self { layer: InputSchema::with_columns(vec![column]) })
    }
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

    /// The width of the encoded column, such as one per option of an enum column.
    fn output_sizes(&self) -> PortSizes {
        single_port(OUTPUT_PORT, self.layer.output_size(0))
    }

    fn as_input_node(&self) -> Option<&dyn InputNode> { Some(self) }
}

impl InputNode for InputColumnNode {

    /// Encodes the column of each row onto the output port.
    fn encode_inputs(&self, rows: &[&[DataStorage]]) -> anyhow::Result<HashMap<&'static str, Array2<f32>>> {
        Ok(single_port(OUTPUT_PORT, self.layer.encode_inputs(rows)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{
        data::{DataType, DesignSchema, SchemaEntry},
        graph::designer::GraphDesigner,
        nodes::{INPUT_PORT, registry::node_type}
    };

    /// Rows with inputs `x` (decimal) and `colour` (enum of 3), and output `label` (enum of 2).
    fn sheet() -> anyhow::Result<DataSheet> {
        let entry = |name: &str, data_type| SchemaEntry { name: name.into(), data_type };
        let schema = DesignSchema {
            inputs: vec![entry("x", DataType::Decimal), entry("colour", DataType::Enum)],
            outputs: vec![entry("label", DataType::Enum)]
        };
        let mut csv = String::from("x,colour,label\n");
        for i in 0 .. 12 {
            let colour = ["red", "green", "blue"][i % 3];
            csv.push_str(&format!("{i},{colour},{}\n", if colour == "red" { "warm" } else { "cool" }));
        }
        DataSheet::from_csv(schema.to_schema(), &csv)
    }

    /// Creates a node of `node_type_name` for `column`, fed `fed` scores if it has an input port.
    /// `x` is read as a decimal and every other column as an enum.
    fn create(node_type_name: &str, column: &str, fed: usize) -> anyhow::Result<Box<dyn ModelNode>> {
        let node_type = node_type(node_type_name)?;
        let data_type = if column == "x" { "Decimal" } else { "Enum" };
        let params = [
            (COLUMN_PARAM, DataStorage::Enum(column.into())),
            (DATA_TYPE_PARAM, DataStorage::Enum(data_type.into()))
        ]
            .into_iter()
            .collect();
        (node_type.create)(&sheet()?, &params, &single_port(INPUT_PORT, fed))
    }

    #[test]
    fn input_columns_are_as_wide_as_their_encoding() -> anyhow::Result<()> {
        assert_eq!(create("InputColumn", "x", 0)?.output_sizes()[OUTPUT_PORT], 1);
        assert_eq!(create("InputColumn", "colour", 0)?.output_sizes()[OUTPUT_PORT], 3);
        Ok(())
    }

    #[test]
    fn columns_must_exist_with_the_right_role() -> anyhow::Result<()> {
        let missing = create("InputColumn", "nope", 0).expect_err("missing column found");
        let wrong_role = create("InputColumn", "label", 0).expect_err("output column read as an input");
        let unset = create("OutputColumn", "", 2).expect_err("empty column name found");

        assert!(format!("{missing:#}").contains("no input column named \"nope\""), "{missing:#}");
        assert!(format!("{wrong_role:#}").contains("no input column named \"label\""), "{wrong_role:#}");
        assert!(format!("{unset:#}").contains("no output column named \"\""), "{unset:#}");
        Ok(())
    }

    #[test]
    fn columns_must_have_the_data_type_the_node_names() -> anyhow::Result<()> {
        let node_type = node_type("InputColumn")?;
        let params = |data_type: &str| [
            (COLUMN_PARAM, DataStorage::Enum("x".into())),
            (DATA_TYPE_PARAM, DataStorage::Enum(data_type.into()))
        ]
            .into_iter()
            .collect::<Params>();

        let wrong = (node_type.create)(&sheet()?, &params("Enum"), &PortSizes::default()).expect_err("wrong data type read");
        let unknown = (node_type.create)(&sheet()?, &params("Float"), &PortSizes::default()).expect_err("unknown data type read");

        assert!(format!("{wrong:#}").contains("holds Decimal values but the node reads it as Enum"), "{wrong:#}");
        assert!(format!("{unknown:#}").contains("\"Float\" is not a data type"), "{unknown:#}");
        Ok(())
    }

    #[test]
    fn output_columns_need_one_score_per_option() -> anyhow::Result<()> {
        create("OutputColumn", "label", 2)?;

        let error = create("OutputColumn", "label", 3).expect_err("wrongly sized output built");

        assert!(format!("{error:#}").contains("needs 2 scores but is fed 3"), "{error:#}");
        Ok(())
    }

    #[test]
    fn several_columns_join_into_one_weights_node() -> anyhow::Result<()> {
        let sheet = sheet()?;
        let mut designer = GraphDesigner::new();
        let x = designer.add_node("InputColumn")?;
        let colour = designer.add_node("InputColumn")?;
        let weights = designer.add_node("Weights")?;
        let label = designer.add_node("OutputColumn")?;
        designer.set_param(x, COLUMN_PARAM, DataStorage::Enum("x".into()))?;
        designer.set_param(colour, COLUMN_PARAM, DataStorage::Enum("colour".into()))?;
        designer.set_param(colour, DATA_TYPE_PARAM, DataStorage::Enum("Enum".into()))?;
        designer.set_param(label, COLUMN_PARAM, DataStorage::Enum("label".into()))?;
        designer.set_param(label, DATA_TYPE_PARAM, DataStorage::Enum("Enum".into()))?;
        designer.set_param(weights, "depth", DataStorage::Integer(2))?;
        designer.connect(x, OUTPUT_PORT, weights, INPUT_PORT)?;
        designer.connect(colour, OUTPUT_PORT, weights, INPUT_PORT)?;
        designer.connect(weights, OUTPUT_PORT, label, INPUT_PORT)?;
        let mut model = designer.build(&sheet)?;

        for _ in 0 .. 300 {
            model.train(&sheet, 0.1, 4)?;
        }

        // the colour alone decides the label, so it must be learned exactly
        let evaluation = model.evaluate(&sheet)?;
        assert!(
            matches!(evaluation.columns().as_slice(), [crate::model::ColumnScore::Accuracy { accuracy, .. }] if *accuracy == 1.0),
            "{evaluation}"
        );
        Ok(())
    }
}
