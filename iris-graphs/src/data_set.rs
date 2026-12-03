use anyhow::Context;
use clap::ValueEnum;
use tutor_core::{
    data::{DataSheet, DataStorage, DataType},
    graph::designer::GraphDesigner,
    nodes::{INPUT_PORT, OUTPUT_PORT, input_column::{COLUMN_PARAM, DATA_TYPES, DATA_TYPE_PARAM}}
};
use uuid::Uuid;

pub mod breast_cancer;
pub mod census;
pub mod iris;
pub mod wikipedia_colors;

/// The data sets that can be loaded to train and test a model.
///
/// Variants:
/// * Iris: Iris flower measurements classified into 3 species.
/// * BreastCancer: Tumor measurements classified as benign or malignant.
/// * Census: Census details of a person, used to predict whether their income is over $50K and
///   their age.
/// * WikipediaColors: Wikipedia color hex codes, used to predict each color's hue, saturation,
///   and lightness.
#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DataSet {
    Iris,
    BreastCancer,
    Census,
    WikipediaColors
}

impl DataSet {
    /// Loads every row of this data set from the hugging face cache, split into training and
    /// validation sheets.
    ///
    /// # Errors
    /// * The data set cannot be downloaded or parsed.
    pub async fn load_data(&self) -> anyhow::Result<(DataSheet, DataSheet)> {
        match self {
            DataSet::Iris => iris::load_data().await,
            DataSet::BreastCancer => breast_cancer::load_data().await,
            DataSet::Census => census::load_data().await,
            DataSet::WikipediaColors => wikipedia_colors::load_data().await
        }
    }

    /// Builds an untrained graph shaped for this data set.
    ///
    /// Each data set has its own chain of nodes, sized from tuning runs, starting with an
    /// `InputColumn` node per input column of `sample_data` and ending with a scores `Weights`
    /// node and an `OutputColumn` node per output column, see `Chain`.
    ///
    /// # Errors
    /// * The columns of `sample_data` cannot be fitted to converters.
    /// * A node cannot be added to the graph.
    pub fn design_model(&self, sample_data: &DataSheet) -> anyhow::Result<GraphDesigner> {
        let chain = Chain::start(sample_data)?;
        match self {
            DataSet::Iris => iris::design_model(chain),
            DataSet::BreastCancer => breast_cancer::design_model(chain),
            DataSet::Census => census::design_model(chain),
            DataSet::WikipediaColors => wikipedia_colors::design_model(chain)
        }
    }
}

impl DataSet {
    /// This data set's untrained graph written as a `.tutordesign` file for the model editor.  The
    /// editor works the schema out from the column nodes, and lays the tiles out by depth since
    /// the file has no positions.
    ///
    /// # Errors
    /// * The graph cannot be designed or written, see `design_model`.
    pub fn design_file(&self, sample_data: &DataSheet) -> anyhow::Result<String> {
        let saved = serde_json::from_str::<serde_json::Value>(&self.design_model(sample_data)?.serialize()?)?;
        Ok(serde_json::to_string_pretty(&saved)?)
    }
}

/// Builds a graph whose nodes run one after another, each reading the output port of the node
/// before it.  Starts with an `InputColumn` node per input column, all joined into the first node
/// added, and is closed off with a scores `Weights` node and an `OutputColumn` node per output
/// column, each reading the last node added.
///
/// Fields:
/// * designer: The graph built so far.
/// * last: The nodes the next node reads from, joined in order.
/// * outputs: Every output column, its data type, and how many scores it needs, in column order.
pub(crate) struct Chain {
    designer: GraphDesigner,
    last: Vec<Uuid>,
    outputs: Vec<(String, DataType, usize)>
}

impl Chain {
    /// Starts a chain with an `InputColumn` node per input column of `sample_data`, in column
    /// order.
    pub(crate) fn start(sample_data: &DataSheet) -> anyhow::Result<Self> {
        let mut designer = GraphDesigner::new();
        let mut last = Vec::new();
        let inputs = sample_data
            .build_input_schema()
            .context("failed to fit the input columns")?;
        for (column, _) in inputs {
            let data_type = column_type(sample_data, &column)?;
            last.push(add_column(&mut designer, "InputColumn", column, data_type)?);
        }
        let outputs = sample_data
            .build_output_schema()
            .context("failed to fit the output columns")?
            .into_iter()
            .map(|(column, converter)| Ok((column.clone(), column_type(sample_data, &column)?, converter.num_weights())))
            .collect::<anyhow::Result<_>>()?;
        Ok(Self { designer, last, outputs })
    }

    /// Adds a `Weights` node with `depth` outputs and the given weight decay.
    pub(crate) fn weights(mut self, depth: usize, weight_decay: f32) -> anyhow::Result<Self> {
        let id = self.push("Weights")?;
        set_weights(&mut self.designer, id, depth, weight_decay)?;
        Ok(self)
    }

    /// Adds a `ZeroNegative` (ReLU) node.
    pub(crate) fn relu(mut self) -> anyhow::Result<Self> {
        self.push("ZeroNegative")?;
        Ok(self)
    }

    /// Closes the chain with a scores `Weights` node per output column, giving one score per
    /// option of the column with the given weight decay, each feeding an `OutputColumn` node.
    /// Gives the graph.
    pub(crate) fn finish(mut self, weight_decay: f32) -> anyhow::Result<GraphDesigner> {
        let sources = std::mem::take(&mut self.last);
        for (column, data_type, width) in std::mem::take(&mut self.outputs) {
            let scores = self.designer.add_node("Weights")?;
            set_weights(&mut self.designer, scores, width, weight_decay)?;
            for source in &sources {
                self.designer.connect(*source, OUTPUT_PORT, scores, INPUT_PORT)?;
            }

            let output = add_column(&mut self.designer, "OutputColumn", column, data_type)?;
            self.designer.connect(scores, OUTPUT_PORT, output, INPUT_PORT)?;
        }
        Ok(self.designer)
    }

    /// Adds a node reading from the last nodes and makes it the last node.
    fn push(&mut self, node_type: &str) -> anyhow::Result<Uuid> {
        let id = self.designer.add_node(node_type)?;
        for source in &self.last {
            self.designer.connect(*source, OUTPUT_PORT, id, INPUT_PORT)?;
        }
        self.last = vec![id];
        Ok(id)
    }
}

/// Adds a column node of `node_type` for `column`, holding values of `data_type`.
fn add_column(designer: &mut GraphDesigner, node_type: &str, column: String, data_type: DataType) -> anyhow::Result<Uuid> {
    let type_name = DATA_TYPES
        .iter()
        .find(|(known, _)| *known == data_type)
        .map(|(_, name)| *name)
        .context("the column's data type has no name")?;
    let id = designer.add_node(node_type)?;
    designer.set_param(id, COLUMN_PARAM, DataStorage::Enum(column))?;
    designer.set_param(id, DATA_TYPE_PARAM, DataStorage::Enum(type_name.into()))?;
    Ok(id)
}

/// The data type of `column` in `sheet`'s schema.
fn column_type(sheet: &DataSheet, column: &str) -> anyhow::Result<DataType> {
    sheet
        .schema()
        .iter()
        .find(|(name, _)| name.as_str() == column)
        .map(|(_, (data_type, _))| *data_type)
        .with_context(|| format!("column {column} is not in the schema"))
}

/// Sets a `Weights` node's depth and weight decay.
fn set_weights(designer: &mut GraphDesigner, id: Uuid, depth: usize, weight_decay: f32) -> anyhow::Result<()> {
    designer.set_param(id, "depth", DataStorage::Integer(i32::try_from(depth)?))?;
    designer.set_param(id, "weight_decay", DataStorage::Decimal(weight_decay))
}

#[cfg(test)]
mod tests {
    use super::*;

    use tutor_core::data::{DesignSchema, Role, SchemaEntry};

    /// The input and output columns of `sheet` with their data types, each list in column order.
    fn sheet_schema(sheet: &DataSheet) -> anyhow::Result<DesignSchema> {
        let mut columns = sheet
            .schema()
            .iter()
            .map(|(name, (data_type, role))| Ok((sheet.column_idx(name.as_str())?, name.clone(), *data_type, *role)))
            .collect::<anyhow::Result<Vec<_>>>()?;
        columns.sort_by_key(|(idx, ..)| *idx);

        let mut schema = DesignSchema::default();
        for (_, name, data_type, role) in columns {
            let entries = match role {
                Role::Input => &mut schema.inputs,
                Role::Output => &mut schema.outputs
            };
            entries.push(SchemaEntry { name, data_type });
        }
        Ok(schema)
    }

    /// Every data set with its design file under the editor's `designs/`.
    const DESIGNS: [(DataSet, &str); 4] = [
        (DataSet::Iris, "iris"),
        (DataSet::BreastCancer, "breast-cancer"),
        (DataSet::Census, "census"),
        (DataSet::WikipediaColors, "wikipedia-colors")
    ];

    #[tokio::test]
    async fn saved_designs_match_their_data_sets_and_build() -> anyhow::Result<()> {
        for (data_set, name) in DESIGNS {
            let path = format!("{}/../editor/designs/{name}.tutordesign", env!("CARGO_MANIFEST_DIR"));
            let text = std::fs::read_to_string(&path).with_context(|| format!("failed to read {path}"))?;
            let (train, _) = data_set.load_data().await?;

            // the column nodes list the data set's columns, and the graph builds and runs on its rows
            let designer = GraphDesigner::deserialize(&text)?;
            assert_eq!(designer.schema()?, sheet_schema(&train)?, "{name}");
            assert_eq!(designer.nodes().len(), data_set.design_model(&train)?.nodes().len(), "{name}");
            designer
                .build(&train)
                .with_context(|| format!("{name} does not build"))?;
        }
        Ok(())
    }
}
