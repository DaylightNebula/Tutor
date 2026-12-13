use std::time::Instant;

use clap::ValueEnum;
use tutor_core::{
    data::DataSheet,
    graph::{design::DesignGraph, model::ModelGraph}
};

pub mod breast_cancer;
pub mod census;
pub mod imdb;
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
    WikipediaColors,
    Imdb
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
            DataSet::WikipediaColors => wikipedia_colors::load_data().await,
            DataSet::Imdb => imdb::load_data().await
        }
    }

    /// Builds an untrained design shaped for this data set, sized from tuning runs.
    ///
    /// # Errors
    /// * A node cannot be added to the design.
    pub fn design_model(&self) -> anyhow::Result<DesignGraph> {
        match self {
            DataSet::Iris => iris::design_model(),
            DataSet::BreastCancer => breast_cancer::design_model(),
            DataSet::Census => census::design_model(),
            DataSet::WikipediaColors => wikipedia_colors::design_model(),
            DataSet::Imdb => imdb::design_model()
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
    pub fn design_file(&self) -> anyhow::Result<String> {
        let saved = serde_json::to_value(self.design_model()?)?;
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
        let start_time = Instant::now();
        let loss = model.train_epoch(data, learning_rate, batch_size)?;
        if loss < best_loss * (1.0 - min_improve) {
            best_loss = loss;
            since_best = 0;
        } else {
            since_best += 1;
        }
        println!(
            "Epoch {epochs}: loss {loss:.4}, best {best_loss:.4}, {since_best}/{patience} without improving, took {} ms",
            start_time.elapsed().as_millis()
        );
    }
    Ok((epochs, best_loss))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use anyhow::Context;
    use tutor_core::data::DataStorage;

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
            assert_eq!(design.nodes.len(), data_set.design_model()?.nodes.len(), "{name}");
            ModelGraph::from_design_graph(&design, &train).with_context(|| format!("{name} does not convert"))?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn saved_models_load_and_score_their_test_rows() -> anyhow::Result<()> {
        for (data_set, name) in FILES {
            let path = format!("{}/models/{name}-1.tutor", env!("CARGO_MANIFEST_DIR"));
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
            let model = ModelGraph::from_design_graph(&data_set.design_model()?, &train)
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
        let mut model = ModelGraph::from_design_graph(&DataSet::Iris.design_model()?, &train)?;

        let first_loss = model.train_epoch(&train, 0.05, 32)?;
        let (_, best_loss) = train_to_plateau(&mut model, &train, 0.05, 32, 1e-4, 50)?;
        assert!(best_loss < first_loss, "loss went from {first_loss} to {best_loss}");

        let evaluation = model.evaluate(&test)?;
        for score in evaluation.columns() {
            let tutor_core::utils::ColumnScore::Accuracy { accuracy, .. } = score
                else { panic!("iris only has enum outputs: {evaluation}") };
            assert!(*accuracy >= 0.9, "{evaluation}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn saved_models_load_and_predict_the_same() -> anyhow::Result<()> {
        let (train, test) = DataSet::Census.load_data().await?;
        let mut model = ModelGraph::from_design_graph(&DataSet::Census.design_model()?, &train)?;
        model.train_epoch(&train, 0.05, 32)?;

        let loaded: ModelGraph = serde_json::from_str(&serde_json::to_string(&model)?)?;
        for row in named_rows(&test)?.into_iter().take(200) {
            let inputs = row.into_iter().collect();
            assert_eq!(model.forward(&inputs)?, loaded.forward(&inputs)?);
        }
        Ok(())
    }
}
