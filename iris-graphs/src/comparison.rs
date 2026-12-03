//! Checks that the graph versions of the data set models behave like the layer versions they
//! were converted from in the `iris` crate.

use std::sync::atomic::AtomicBool;

use anyhow::Context;
use serde_json::{Value, json};
use tutor_core::{
    data::{DataSheet, DataStorage},
    designer::ModelDesigner,
    graph::model::GraphModel,
    layers::{input_schema::InputSchema, output_schema::OutputSchema, weights::Weights, zero_neg::ZeroNegative},
    model::{ColumnScore, Model}
};

use crate::data_set::DataSet;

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
/// from the training rows.
async fn both_models(data_set: DataSet) -> anyhow::Result<(DataSheet, DataSheet, Model, GraphModel)> {
    let (train, test) = data_set.load_data().await?;
    let num_outputs = train
        .build_output_schema()?
        .iter()
        .map(|(_, converter)| converter.num_weights())
        .sum();

    let layers = layer_design(data_set, num_outputs)?.build(&train)?;
    let graph = data_set
        .design_model(&train)?
        .build(&train)?;
    Ok((train, test, layers, graph))
}

/// The graph model with every `Weights` node's weights replaced by the layer model's, matched up
/// in run order.  Both models are chains, except the graph gives each output column its own
/// scores `Weights` node, so the layer model's last weights are split between them by column.
fn copy_weights(layers: &Model, graph: &GraphModel) -> anyhow::Result<GraphModel> {
    // every weights layer of the layer model, saved without its typetag name
    let mut layer_weights = Vec::new();
    for id in layers.order() {
        let mut saved = serde_json::to_value(layers.nodes()[id].layer())?;
        let fields = saved
            .as_object_mut()
            .context("saved layers are json objects")?;
        if fields.remove("type") == Some(Value::from("Weights")) {
            layer_weights.push(saved);
        }
    }

    let graph_weights = graph
        .order()
        .iter()
        .filter(|id| *graph.nodes()[*id].node_type() == "Weights")
        .collect::<Vec<_>>();
    let scores = layer_weights
        .pop()
        .context("the layer model has no weights layers")?;
    anyhow::ensure!(
        graph_weights.len() > layer_weights.len(),
        "the layer model has {} hidden weights layers but the graph has {} weights nodes",
        layer_weights.len(), graph_weights.len()
    );
    let (graph_hidden, graph_scores) = graph_weights.split_at(layer_weights.len());

    // the last layer's columns, split in order between the graph's scores nodes
    let mut offset = 0;
    for id in graph_scores {
        let DataStorage::Integer(depth) = graph.nodes()[*id].params()["depth"] else {
            anyhow::bail!("{} has no integer depth", graph.describe(id));
        };
        let depth = usize::try_from(depth)?;
        layer_weights.push(weight_columns(&scores, offset, depth)?);
        offset += depth;
    }

    // a weights node is saved as its weights layer under `layer`
    let mut saved = serde_json::from_str::<Value>(&graph.serialize()?)?;
    for (id, weights) in graph_hidden.iter().chain(graph_scores).zip(layer_weights) {
        saved["nodes"][id.to_string()]["node"] = json!({ "type": "Weights", "layer": weights });
    }
    GraphModel::deserialize(&saved.to_string())
}

/// The saved weights layer `weights` cut down to its outputs `offset .. offset + depth`.  Its
/// weights are saved row major as `width` × total depth, with one bias per output.
fn weight_columns(weights: &Value, offset: usize, depth: usize) -> anyhow::Result<Value> {
    let numbers = |value: &Value| -> anyhow::Result<Vec<f64>> {
        value["data"]
            .as_array()
            .context("saved arrays have a data list")?
            .iter()
            .map(|number| number
                .as_f64()
                .context("saved arrays hold numbers"))
            .collect()
    };
    let contents = &weights["contents"];
    let total = weights["depth"]
        .as_u64()
        .context("saved weights have a depth")? as usize;
    let all_weights = numbers(&contents["weights"])?;
    let width = all_weights.len() / total;

    let kept = (0 .. width)
        .flat_map(|row| all_weights[row * total + offset .. row * total + offset + depth].to_vec())
        .collect::<Vec<_>>();
    let biases = numbers(&contents["biases"])?[offset .. offset + depth].to_vec();

    let mut cut = weights.clone();
    cut["depth"] = depth.into();
    cut["contents"]["weights"] = json!({ "v": 1, "dim": [width, depth], "data": kept });
    cut["contents"]["biases"] = json!({ "v": 1, "dim": [depth], "data": biases });
    Ok(cut)
}

/// Checks two sets of scores match column by column: accuracies within `accuracy_tolerance` and
/// mean absolute errors within `error_tolerance` as a fraction of the layer model's error.
fn assert_scores_close(
    layer_scores: &[ColumnScore],
    graph_scores: &[ColumnScore],
    accuracy_tolerance: f32,
    error_tolerance: f32
) {
    assert_eq!(layer_scores.len(), graph_scores.len(), "{layer_scores:?} vs {graph_scores:?}");
    for (layer, graph) in layer_scores.iter().zip(graph_scores) {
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

/// With the layer model's weights copied in, the graph must predict and score the test rows
/// exactly as the layer model does.
async fn same_weights_predict_the_same(data_set: DataSet) -> anyhow::Result<()> {
    let (train, test, mut layers, graph) = both_models(data_set).await?;

    // a few epochs so the weights are not just their random starting values
    layers.train(&train, 0.05, 32)?;
    layers.train(&train, 0.05, 32)?;
    let graph = copy_weights(&layers, &graph)?;

    assert_eq!(layers.evaluate(&test)?, graph.evaluate(&test)?);
    for row in test.iter() {
        assert_eq!(layers.predict(row)?, graph.predict(row)?);
    }
    Ok(())
}

/// From the same starting weights, full batch training must follow the same losses epoch by
/// epoch.  Rows are shuffled inside the batch, which only changes the order gradients are summed
/// in, so losses may differ by rounding.
async fn same_start_trains_the_same(data_set: DataSet, epochs: u32) -> anyhow::Result<()> {
    let (train, test, mut layers, graph) = both_models(data_set).await?;
    let mut graph = copy_weights(&layers, &graph)?;
    let rows = train
        .iter()
        .count();

    let layer_encoded = layers.encode(&train)?;
    let graph_encoded = graph.encode(&train)?;
    for epoch in 1 ..= epochs {
        let layer_loss = layers.train_encoded(&layer_encoded, 0.05, rows)?;
        let graph_loss = graph.train_encoded(&graph_encoded, 0.05, rows)?;
        assert!(
            (layer_loss - graph_loss).abs() <= layer_loss.abs() * 1e-3,
            "epoch {epoch}: layer loss {layer_loss} vs graph loss {graph_loss}"
        );
    }

    assert_scores_close(layers.evaluate(&test)?.columns(), graph.evaluate(&test)?.columns(), 0.01, 1e-2);
    Ok(())
}

/// Trained separately from their own random weights until the loss plateaus, as the binaries
/// train, both kinds of model must reach similar test scores.
async fn trained_to_a_plateau_score_alike(data_set: DataSet, accuracy_tolerance: f32) -> anyhow::Result<()> {
    let (train, test, mut layers, mut graph) = both_models(data_set).await?;

    layers.train_with_progress(&train, 0.05, 32, 1e-4, 50, 0, &AtomicBool::new(false), |_| {})?;
    graph.train_with_progress(&train, 0.05, 32, 1e-4, 50, 0, &AtomicBool::new(false), |_| {})?;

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
