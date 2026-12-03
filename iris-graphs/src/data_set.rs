use anyhow::Context;
use clap::ValueEnum;
use tutor_core::{
    data::{DataSheet, DataStorage},
    graph::designer::GraphDesigner,
    nodes::{INPUT_PORT, OUTPUT_PORT}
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
    /// `InputSchema` node and ending with an `OutputSchema` node.  The last `Weights` node gives
    /// one score per output option found in `sample_data`, so it matches the `OutputSchema` built
    /// from the same rows.
    ///
    /// # Errors
    /// * The output columns of `sample_data` cannot be fitted to converters.
    /// * A node cannot be added to the graph.
    pub fn design_model(&self, sample_data: &DataSheet) -> anyhow::Result<GraphDesigner> {
        // one score per option of every output column
        let num_outputs = sample_data
            .build_output_schema()
            .context("failed to count the output options")?
            .iter()
            .map(|(_, converter)| converter.num_weights())
            .sum();

        match self {
            DataSet::Iris => iris::design_model(num_outputs),
            DataSet::BreastCancer => breast_cancer::design_model(num_outputs),
            DataSet::Census => census::design_model(num_outputs),
            DataSet::WikipediaColors => wikipedia_colors::design_model(num_outputs)
        }
    }
}

/// Builds a graph whose nodes run one after another, each reading the output port of the node
/// before it.  Starts with an `InputSchema` node and is closed off with an `OutputSchema` node.
///
/// Fields:
/// * designer: The graph built so far.
/// * last: The most recently added node, which the next node reads from.
pub(crate) struct Chain {
    designer: GraphDesigner,
    last: Uuid
}

impl Chain {
    /// Starts a chain with an `InputSchema` node labelled `inputs`.
    pub(crate) fn start() -> anyhow::Result<Self> {
        let mut designer = GraphDesigner::new();
        let last = designer.add_node("InputSchema")?;
        designer.set_label(last, Some("inputs".into()))?;
        Ok(Self { designer, last })
    }

    /// Adds a `Weights` node with `depth` outputs and the given weight decay.
    pub(crate) fn weights(mut self, label: &str, depth: usize, weight_decay: f32) -> anyhow::Result<Self> {
        let id = self.push("Weights", label)?;
        self.designer.set_param(id, "depth", DataStorage::Integer(i32::try_from(depth)?))?;
        self.designer.set_param(id, "weight_decay", DataStorage::Decimal(weight_decay))?;
        Ok(self)
    }

    /// Adds a `ZeroNegative` (ReLU) node.
    pub(crate) fn relu(mut self, label: &str) -> anyhow::Result<Self> {
        self.push("ZeroNegative", label)?;
        Ok(self)
    }

    /// Closes the chain with an `OutputSchema` node labelled `outputs` and gives the graph.
    pub(crate) fn finish(mut self) -> anyhow::Result<GraphDesigner> {
        self.push("OutputSchema", "outputs")?;
        Ok(self.designer)
    }

    /// Adds a labelled node reading from the last node and makes it the last node.
    fn push(&mut self, node_type: &str, label: &str) -> anyhow::Result<Uuid> {
        let id = self.designer.add_node(node_type)?;
        self.designer.set_label(id, Some(label.into()))?;
        self.designer.connect(self.last, OUTPUT_PORT, id, INPUT_PORT)?;
        self.last = id;
        Ok(id)
    }
}
