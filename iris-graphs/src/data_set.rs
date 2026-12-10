use anyhow::Context;
use clap::ValueEnum;
use tutor_core::{
    data::{DataSheet, DataStorage, DataType},
    graph::{GraphNodeType, design::{DesignGraph, DesignNode}, model::ModelGraph},
    nodes::{
        combine::{self, CombineNode}, input_cell::{self, DATA_TYPES, InputColumnNode},
        output_cell::{self, OutputColumnNode}, splitter::{self, SplitterNode},
        weights::{self, WeightsNode}, zero_neg::{self, ZeroNegativeNode}
    }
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

    /// Builds an untrained design shaped for this data set.
    ///
    /// Each data set has its own chain of nodes, sized from tuning runs, starting with an
    /// `InputColumn` node per input column of `sample_data` joined by a `Combine` node, and ending
    /// with a scores `Weights` node split between an `OutputColumn` node per output column, see
    /// `Chain`.
    ///
    /// # Errors
    /// * The columns of `sample_data` cannot be fitted to converters.
    /// * A node cannot be added to the design.
    pub fn design_model(&self, sample_data: &DataSheet) -> anyhow::Result<DesignGraph> {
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
    /// This data set's untrained design written as a `.tutordesign` file for the model editor.
    /// Keys are sorted so the file is the same every time, and the editor lays the tiles out by
    /// depth since the file has no positions.
    ///
    /// # Errors
    /// * The design cannot be built or written, see `design_model`.
    pub fn design_file(&self, sample_data: &DataSheet) -> anyhow::Result<String> {
        let saved = serde_json::to_value(self.design_model(sample_data)?)?;
        Ok(serde_json::to_string_pretty(&saved)?)
    }
}

/// Trains `model` until its loss stops improving, as the binary trains.
///
/// Runs epochs until `patience` epochs in a row fail to lower the best loss by at least the
/// fraction `min_improve`.  Gives the number of epochs run and the best loss.
pub(crate) fn train_to_plateau(
    model: &mut ModelGraph,
    data: &DataSheet,
    learning_rate: f32,
    batch_size: usize,
    min_improve: f32,
    patience: usize
) -> anyhow::Result<(usize, f32)> {
    let mut best_loss = f32::INFINITY;
    let mut epochs = 0;
    let mut since_best = 0;
    while since_best < patience {
        epochs += 1;
        let loss = model.train_epoch(data, learning_rate, batch_size)?;
        if loss < best_loss * (1.0 - min_improve) {
            best_loss = loss;
            since_best = 0;
        } else {
            since_best += 1;
        }
    }
    Ok((epochs, best_loss))
}

/// Builds a design whose nodes run one after another, each reading the output port of the node
/// before it.  Starts with an `InputColumn` node per input column joined by a `Combine` node, and
/// is closed off with a scores `Weights` node, split by a `Splitter` node when there are several
/// output columns, feeding an `OutputColumn` node per output column.
///
/// Fields:
/// * design: The design built so far.
/// * last: The node and output port the next node reads from.
/// * outputs: Every output column and its data type, in column order.
/// * scores_width: How many scores every output column needs together, one per enum option and
///   one per number.
pub(crate) struct Chain {
    design: DesignGraph,
    last: (Uuid, Uuid),
    outputs: Vec<(String, DataType)>,
    scores_width: usize
}

impl Chain {
    /// Starts a chain with an `InputColumn` node per input column of `sample_data`, in column
    /// order, joined by a `Combine` node.
    pub(crate) fn start(sample_data: &DataSheet) -> anyhow::Result<Self> {
        let mut design = DesignGraph::new();
        let inputs = sample_data
            .build_input_schema()
            .context("failed to fit the input columns")?;

        // join every input column in column order
        let combine = add_node(&mut design, CombineNode::type_id(), &[(combine::COUNT_PARAM, DataStorage::Integer(i32::try_from(inputs.len())?))])?;
        for (index, (column, _)) in inputs.into_iter().enumerate() {
            let data_type = column_type(sample_data, &column)?;
            let input = add_node(&mut design, InputColumnNode::type_id(), &[
                (input_cell::COLUMN_PARAM, DataStorage::Enum(column)),
                (input_cell::DATA_TYPE_PARAM, DataStorage::Enum(type_name(data_type)?.into()))
            ])?;
            design.link(input, input_cell::OUTPUT, combine, combine::input_port(index))?;
        }

        let output_schema = sample_data
            .build_output_schema()
            .context("failed to fit the output columns")?;
        let scores_width = output_schema
            .iter()
            .map(|(_, converter)| converter.num_weights())
            .sum();
        let outputs = output_schema
            .into_iter()
            .map(|(column, _)| Ok((column.clone(), column_type(sample_data, &column)?)))
            .collect::<anyhow::Result<_>>()?;
        Ok(Self { design, last: (combine, combine::OUTPUT), outputs, scores_width })
    }

    /// Adds a `Weights` node with `depth` outputs and the given weight decay.
    pub(crate) fn weights(mut self, depth: usize, weight_decay: f32) -> anyhow::Result<Self> {
        let id = add_node(&mut self.design, WeightsNode::type_id(), &[
            (weights::DEPTH_PARAM, DataStorage::Integer(i32::try_from(depth)?)),
            (weights::WEIGHT_DECAY_PARAM, DataStorage::Decimal(weight_decay))
        ])?;
        self.push(id, weights::INPUT, weights::OUTPUT)?;
        Ok(self)
    }

    /// Adds a `ZeroNegative` (ReLU) node.
    pub(crate) fn relu(mut self) -> anyhow::Result<Self> {
        let id = add_node(&mut self.design, ZeroNegativeNode::type_id(), &[])?;
        self.push(id, zero_neg::INPUT, zero_neg::OUTPUT)?;
        Ok(self)
    }

    /// Closes the chain with a scores `Weights` node giving one score per option of every output
    /// column, with the given weight decay.  The scores feed an `OutputColumn` node per output
    /// column, cut between them by a `Splitter` node when there are several.  Gives the design.
    pub(crate) fn finish(mut self, weight_decay: f32) -> anyhow::Result<DesignGraph> {
        let outputs = std::mem::take(&mut self.outputs);
        let width = self.scores_width;
        let chain = self.weights(width, weight_decay)?;
        let mut design = chain.design;
        let (scores, scores_port) = chain.last;

        // a single output column reads the scores directly
        if let [(column, data_type)] = outputs.as_slice() {
            let output = add_output(&mut design, column, *data_type)?;
            design.link(scores, scores_port, output, output_cell::INPUT)?;
            return Ok(design);
        }

        // several output columns each read their slice of the scores
        let mut params = vec![(splitter::COUNT_PARAM, DataStorage::Integer(i32::try_from(outputs.len())?))];
        for (index, (column, data_type)) in outputs.iter().enumerate() {
            params.push((splitter::column_param(index), DataStorage::Enum(column.clone())));
            params.push((splitter::data_type_param(index), DataStorage::Enum(type_name(*data_type)?.into())));
        }
        let split = add_node(&mut design, SplitterNode::type_id(), &params)?;
        design.link(scores, scores_port, split, splitter::INPUT)?;
        for (index, (column, data_type)) in outputs.iter().enumerate() {
            let output = add_output(&mut design, column, *data_type)?;
            design.link(split, splitter::output_port(index), output, output_cell::INPUT)?;
        }
        Ok(design)
    }

    /// Links the last node into `id`'s `input` port and makes `id`'s `output` port the last.
    fn push(&mut self, id: Uuid, input: Uuid, output: Uuid) -> anyhow::Result<()> {
        let (last, last_port) = self.last;
        self.design.link(last, last_port, id, input)?;
        self.last = (id, output);
        Ok(())
    }
}

/// Adds a node of type `type_id` with the given param values, giving its ID.
fn add_node(design: &mut DesignGraph, type_id: Uuid, params: &[(Uuid, DataStorage)]) -> anyhow::Result<Uuid> {
    let mut node = DesignNode::from_type_id(type_id)?;
    node.set_params(params
        .iter()
        .cloned()
        .collect())?;
    Ok(design.insert(node))
}

/// Adds an `OutputColumn` node for `column`, holding values of `data_type`.
fn add_output(design: &mut DesignGraph, column: &str, data_type: DataType) -> anyhow::Result<Uuid> {
    add_node(design, OutputColumnNode::type_id(), &[
        (output_cell::COLUMN_PARAM, DataStorage::Enum(column.to_string())),
        (output_cell::DATA_TYPE_PARAM, DataStorage::Enum(type_name(data_type)?.into()))
    ])
}

/// The name column nodes know `data_type` by.
fn type_name(data_type: DataType) -> anyhow::Result<&'static str> {
    DATA_TYPES
        .iter()
        .find(|(known, _)| *known == data_type)
        .map(|(_, name)| *name)
        .context("the column's data type has no name")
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    /// Every data set.
    const DATA_SETS: [DataSet; 4] = [DataSet::Iris, DataSet::BreastCancer, DataSet::Census, DataSet::WikipediaColors];

    /// Every row of `sheet` as its values keyed by column name.
    fn named_rows(sheet: &DataSheet) -> anyhow::Result<Vec<HashMap<String, DataStorage>>> {
        sheet
            .iter()
            .map(|row| row
                .iter()
                .enumerate()
                .map(|(idx, value)| Ok((sheet.column_name(idx)?, value.clone())))
                .collect())
            .collect()
    }

    /// Every data set with its file name under the editor's `designs/` and `models/`.
    const FILES: [(DataSet, &str); 4] = [
        (DataSet::Iris, "iris"),
        (DataSet::BreastCancer, "breast-cancer"),
        (DataSet::Census, "census"),
        (DataSet::WikipediaColors, "wikipedia-colors")
    ];

    #[tokio::test]
    async fn saved_designs_match_their_data_sets_and_convert() -> anyhow::Result<()> {
        for (data_set, name) in FILES {
            let path = format!("{}/../editor/designs/{name}.tutordesign", env!("CARGO_MANIFEST_DIR"));
            let text = std::fs::read_to_string(&path).with_context(|| format!("failed to read {path}"))?;
            let (train, _) = data_set.load_data().await?;

            let design: DesignGraph = serde_json::from_str(&text)?;
            assert_eq!(design.nodes.len(), data_set.design_model(&train)?.nodes.len(), "{name}");
            ModelGraph::from_design_graph(&design, &train).with_context(|| format!("{name} does not convert"))?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn saved_models_load_and_score_their_test_rows() -> anyhow::Result<()> {
        for (data_set, name) in FILES {
            let path = format!("{}/models/{name}-1.tutorgraph", env!("CARGO_MANIFEST_DIR"));
            let text = std::fs::read_to_string(&path).with_context(|| format!("failed to read {path}"))?;
            let (_, test) = data_set.load_data().await?;

            let model: ModelGraph = serde_json::from_str(&text).with_context(|| format!("{name} does not load"))?;
            let evaluation = model.evaluate(&test)?;
            assert_eq!(evaluation.columns().len(), test.build_output_schema()?.len(), "{name}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn designs_convert_and_predict_every_output_column() -> anyhow::Result<()> {
        for data_set in DATA_SETS {
            let (train, test) = data_set.load_data().await?;
            let model = ModelGraph::from_design_graph(&data_set.design_model(&train)?, &train)
                .with_context(|| format!("{data_set:?} does not convert"))?;

            // one prediction per output column, every one of the column's data type
            let row = named_rows(&test)?
                .into_iter()
                .next()
                .context("no test rows")?;
            let inputs = row
                .iter()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect();
            let predictions = model.forward(&inputs)?;
            let outputs = test
                .build_output_schema()?
                .len();
            assert_eq!(predictions.len(), outputs, "{data_set:?}");
            for (id, prediction) in predictions {
                let name = model
                    .get(id)
                    .and_then(|node| node.as_output_node())
                    .context("predictions come from output nodes")?
                    .output_name()
                    .to_string();
                assert_eq!(
                    std::mem::discriminant(&prediction),
                    std::mem::discriminant(&row[&name]),
                    "{data_set:?} {name}: {prediction:?} vs {:?}", row[&name]
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn iris_trains_to_a_good_accuracy() -> anyhow::Result<()> {
        let (train, test) = DataSet::Iris.load_data().await?;
        let mut model = ModelGraph::from_design_graph(&DataSet::Iris.design_model(&train)?, &train)?;

        let first_loss = model.train_epoch(&train, 0.05, 32)?;
        let (_, best_loss) = train_to_plateau(&mut model, &train, 0.05, 32, 1e-4, 50)?;
        assert!(best_loss < first_loss, "loss went from {first_loss} to {best_loss}");

        let evaluation = model.evaluate(&test)?;
        for score in evaluation.columns() {
            let tutor_core::model::ColumnScore::Accuracy { accuracy, .. } = score
                else { panic!("iris only has enum outputs: {evaluation}") };
            assert!(*accuracy >= 0.9, "{evaluation}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn saved_models_load_and_predict_the_same() -> anyhow::Result<()> {
        let (train, test) = DataSet::Census.load_data().await?;
        let mut model = ModelGraph::from_design_graph(&DataSet::Census.design_model(&train)?, &train)?;
        model.train_epoch(&train, 0.05, 32)?;

        let loaded: ModelGraph = serde_json::from_str(&serde_json::to_string(&model)?)?;
        for row in named_rows(&test)?.into_iter().take(200) {
            let inputs = row.into_iter().collect();
            assert_eq!(model.forward(&inputs)?, loaded.forward(&inputs)?);
        }
        Ok(())
    }
}
