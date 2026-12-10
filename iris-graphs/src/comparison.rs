//! Checks that the graph versions of the data set models behave like the layer versions they
//! were converted from in the `iris` crate.

use std::{collections::HashMap, sync::atomic::AtomicBool};

use anyhow::Context;
use tutor_core::{
    data::{DataSheet, DataStorage},
    designer::ModelDesigner,
    graph::model::ModelGraph,
    layers::{input_schema::InputSchema, output_schema::OutputSchema, weights::Weights, zero_neg::ZeroNegative},
    model::{ColumnScore, Model}
};

use crate::data_set::{DataSet, train_to_plateau};

/// The layer design each data set used in the `iris` crate, copied unchanged.
fn layer_design(data_set: DataSet, num_outputs: usize) -> anyhow::Result<ModelDesigner> {
    let designer = Model::designer().add_layer(InputSchema::new())?;
    let designer = match data_set {
        DataSet::Iris => designer
            .add_layer(Weights::random(num_outputs, 1e-2))?,
        DataSet::BreastCancer => designer
            .add_layer(Weights::random(32, 1e-2))?
            .add_layer(ZeroNegative)?
            .add_layer(Weights::random(num_outputs, 1e-2))?,
        DataSet::Census => designer
            .add_layer(Weights::random(64, 3e-3))?
            .add_layer(ZeroNegative)?
            .add_layer(Weights::random(num_outputs, 3e-3))?,
        DataSet::WikipediaColors => designer
            .add_layer(Weights::random(64, 1e-4))?
            .add_layer(ZeroNegative)?
            .add_layer(Weights::random(64, 1e-4))?
            .add_layer(ZeroNegative)?
            .add_layer(Weights::random(num_outputs, 1e-4))?
    };
    designer.add_layer(OutputSchema::new())
}

/// The data set's training and test rows, with an untrained layer model and graph model built
/// from the training rows.  The graph is designed first, then converted.
async fn both_models(data_set: DataSet) -> anyhow::Result<(DataSheet, DataSheet, Model, ModelGraph)> {
    let (train, test) = data_set.load_data().await?;
    let num_outputs = train
        .build_output_schema()?
        .iter()
        .map(|(_, converter)| converter.num_weights())
        .sum();

    let layers = layer_design(data_set, num_outputs)?.build(&train)?;
    let graph = ModelGraph::from_design_graph(&data_set.design_model(&train)?, &train)?;
    Ok((train, test, layers, graph))
}

/// The graph model with every `Weights` node's weights replaced by the layer model's, matched up
/// in run order.  Both models are chains from their inputs to a single scores weights layer, so
/// the weights match one to one.
fn copy_weights(layers: &Model, graph: &ModelGraph) -> anyhow::Result<ModelGraph> {
    // every weights layer's learned contents, in run order
    let mut layer_weights = Vec::new();
    for id in layers.order() {
        let saved = serde_json::to_value(layers.nodes()[id].layer())?;
        if saved["type"] == "Weights" {
            layer_weights.push(saved["contents"].clone());
        }
    }

    // walk the saved graph from its combine node along the chain, collecting weights nodes
    let mut saved = serde_json::to_value(graph)?;
    let nodes = saved["nodes"]
        .as_object()
        .context("saved graphs have a node map")?;
    let mut current = nodes
        .iter()
        .find(|(_, node)| node["data"]["type"] == "Combine")
        .map(|(id, _)| id.clone())
        .context("the graph has no combine node")?;
    let mut graph_weights = Vec::new();
    loop {
        let links = nodes[&current]["outgoing_links"]
            .as_object()
            .context("saved nodes have a link map")?;
        let [link] = links.values().collect::<Vec<_>>()[..]
            else { break };
        current = link[0]
            .as_str()
            .context("links point to a node ID")?
            .to_string();
        if nodes[&current]["data"]["type"] == "Weights" {
            graph_weights.push(current.clone());
        }
    }
    anyhow::ensure!(
        graph_weights.len() == layer_weights.len(),
        "the layer model has {} weights layers but the graph has {} weights nodes",
        layer_weights.len(), graph_weights.len()
    );

    // a weights node saves its weights and biases next to its settings
    for (id, contents) in graph_weights.iter().zip(layer_weights) {
        let data = &mut saved["nodes"][id]["data"];
        data["weights"] = contents["weights"].clone();
        data["biases"] = contents["biases"].clone();
    }
    Ok(serde_json::from_value(saved)?)
}

/// The layer model's prediction for every output column of `row`, keyed by column name.
fn layer_predictions(layers: &Model, sheet: &DataSheet, row: &[DataStorage]) -> anyhow::Result<HashMap<String, DataStorage>> {
    layers
        .predict(row)?
        .into_iter()
        .map(|(idx, value)| Ok((sheet.column_name(idx)?, value)))
        .collect()
}

/// The graph model's prediction for every output column of `row`, keyed by column name.
fn graph_predictions(graph: &ModelGraph, sheet: &DataSheet, row: &[DataStorage]) -> anyhow::Result<HashMap<String, DataStorage>> {
    let inputs = row
        .iter()
        .enumerate()
        .map(|(idx, value)| Ok((sheet.column_name(idx)?, value.clone())))
        .collect::<anyhow::Result<_>>()?;
    graph
        .forward(&inputs)?
        .into_iter()
        .map(|(id, value)| {
            let name = graph
                .get(id)
                .and_then(|node| node.as_output_node())
                .context("predictions come from output nodes")?
                .output_name()
                .to_string();
            Ok((name, value))
        })
        .collect()
}

/// Checks two sets of scores match column by column: accuracies within `accuracy_tolerance` and
/// mean absolute errors within `error_tolerance` as a fraction of the layer model's error.
fn assert_scores_close(
    layer_scores: &[ColumnScore],
    graph_scores: &[ColumnScore],
    accuracy_tolerance: f32,
    error_tolerance: f32
) {
    let column = |score: &ColumnScore| match score {
        ColumnScore::Accuracy { column, .. } | ColumnScore::MeanAbsoluteError { column, .. } => column.clone()
    };
    let mut layer_scores = layer_scores.to_vec();
    let mut graph_scores = graph_scores.to_vec();
    layer_scores.sort_by_key(column);
    graph_scores.sort_by_key(column);

    assert_eq!(layer_scores.len(), graph_scores.len(), "{layer_scores:?} vs {graph_scores:?}");
    for (layer, graph) in layer_scores.iter().zip(&graph_scores) {
        match (layer, graph) {
            (
                ColumnScore::Accuracy { column, accuracy: layer_accuracy },
                ColumnScore::Accuracy { column: graph_column, accuracy: graph_accuracy }
            ) => {
                assert_eq!(column, graph_column);
                assert!(
                    (layer_accuracy - graph_accuracy).abs() <= accuracy_tolerance,
                    "{column}: layers {layer_accuracy} vs graph {graph_accuracy}"
                );
            },
            (
                ColumnScore::MeanAbsoluteError { column, error: layer_error },
                ColumnScore::MeanAbsoluteError { column: graph_column, error: graph_error }
            ) => {
                assert_eq!(column, graph_column);
                assert!(
                    (layer_error - graph_error).abs() <= layer_error.abs() * error_tolerance,
                    "{column}: layers {layer_error} vs graph {graph_error}"
                );
            },
            _ => panic!("scores are of different kinds: {layer:?} vs {graph:?}")
        }
    }
}

/// With the layer model's weights copied in, the graph must predict every test row exactly as
/// the layer model does.
async fn same_weights_predict_the_same(data_set: DataSet) -> anyhow::Result<()> {
    let (train, test, mut layers, graph) = both_models(data_set).await?;

    // a few epochs so the weights are not just their random starting values
    layers.train(&train, 0.05, 32)?;
    layers.train(&train, 0.05, 32)?;
    let graph = copy_weights(&layers, &graph)?;

    for row in test.iter() {
        assert_eq!(layer_predictions(&layers, &test, row)?, graph_predictions(&graph, &test, row)?);
    }
    Ok(())
}

/// From the same starting weights, full batch training must reach the same predictions.  Rows
/// are summed in a different order, so a few rows right on a boundary may round differently.
async fn same_start_trains_the_same(data_set: DataSet, epochs: u32) -> anyhow::Result<()> {
    let (train, test, mut layers, graph) = both_models(data_set).await?;
    let mut graph = copy_weights(&layers, &graph)?;
    let rows = train
        .iter()
        .count();

    let layer_encoded = layers.encode(&train)?;
    for _ in 0 .. epochs {
        layers.train_encoded(&layer_encoded, 0.05, rows)?;
        graph.train_epoch(&train, 0.05, rows)?;
    }

    // nearly every prediction matches
    let mut matching = 0;
    let mut total = 0;
    for row in test.iter() {
        let layer = layer_predictions(&layers, &test, row)?;
        let graph = graph_predictions(&graph, &test, row)?;
        for (column, prediction) in &layer {
            total += 1;
            if graph.get(column) == Some(prediction) { matching += 1; }
        }
    }
    assert!(
        matching as f32 >= total as f32 * 0.99,
        "{data_set:?}: only {matching} of {total} predictions match after {epochs} epochs"
    );
    Ok(())
}

/// Trained separately from their own random weights until the loss plateaus, as the binaries
/// train, both kinds of model must reach similar test scores.
async fn trained_to_a_plateau_score_alike(data_set: DataSet, accuracy_tolerance: f32) -> anyhow::Result<()> {
    let (train, test, mut layers, mut graph) = both_models(data_set).await?;

    layers.train_with_progress(&train, 0.05, 32, 1e-4, 50, 0, &AtomicBool::new(false), |_| {})?;
    train_to_plateau(&mut graph, &train, 0.05, 32, 1e-4, 50)?;

    let layer_scores = layers.evaluate(&test)?;
    let graph_scores = graph.evaluate(&test)?;
    println!("{data_set:?}: layers {layer_scores}, graph {graph_scores}");
    assert_scores_close(layer_scores.columns(), graph_scores.columns(), accuracy_tolerance, 0.25);
    Ok(())
}

#[tokio::test]
async fn iris_same_weights_predict_the_same() -> anyhow::Result<()> {
    same_weights_predict_the_same(DataSet::Iris).await
}

#[tokio::test]
async fn breast_cancer_same_weights_predict_the_same() -> anyhow::Result<()> {
    same_weights_predict_the_same(DataSet::BreastCancer).await
}

#[tokio::test]
async fn census_same_weights_predict_the_same() -> anyhow::Result<()> {
    same_weights_predict_the_same(DataSet::Census).await
}

#[tokio::test]
async fn wikipedia_colors_same_weights_predict_the_same() -> anyhow::Result<()> {
    same_weights_predict_the_same(DataSet::WikipediaColors).await
}

#[tokio::test]
async fn iris_same_start_trains_the_same() -> anyhow::Result<()> {
    same_start_trains_the_same(DataSet::Iris, 50).await
}

#[tokio::test]
async fn breast_cancer_same_start_trains_the_same() -> anyhow::Result<()> {
    same_start_trains_the_same(DataSet::BreastCancer, 50).await
}

#[tokio::test]
async fn census_same_start_trains_the_same() -> anyhow::Result<()> {
    same_start_trains_the_same(DataSet::Census, 5).await
}

#[tokio::test]
async fn wikipedia_colors_same_start_trains_the_same() -> anyhow::Result<()> {
    same_start_trains_the_same(DataSet::WikipediaColors, 50).await
}

#[tokio::test]
async fn iris_trained_to_a_plateau_scores_alike() -> anyhow::Result<()> {
    // 30 test rows, so 0.1 is three rows
    trained_to_a_plateau_score_alike(DataSet::Iris, 0.1).await
}

#[tokio::test]
async fn breast_cancer_trained_to_a_plateau_scores_alike() -> anyhow::Result<()> {
    trained_to_a_plateau_score_alike(DataSet::BreastCancer, 0.05).await
}
