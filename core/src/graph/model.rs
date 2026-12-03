use std::{collections::BTreeMap, sync::atomic::{AtomicBool, Ordering}, time::Instant};

use ahash::{HashMap, HashMapExt};
use anyhow::Context;
use getset::Getters;
use ndarray::{Array2, ArrayView2, Axis, CowArray, Ix2, s};
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::{
    data::{DataSheet, DataStorage},
    graph::{check_format, describe_node, mark_format, port_sources, static_params},
    model::{Evaluation, TrainingProgress, TrainingSummary},
    nodes::{ModelNode, Params, inputs::InputNode, outputs::OutputNode, registry::node_type}
};

/// The `format` field of saved graph models.
const MODEL_FORMAT: &str = "tutor-graph-model";

/// The newest version of saved graph models this code reads and the version it writes.  Version 2
/// lists several sources per input port.
const MODEL_VERSION: u32 = 2;

/// A trainable graph of [`ModelNode`]s, built by a
/// [`GraphDesigner`](crate::graph::designer::GraphDesigner).
///
/// Input nodes encode data sheet rows, every other node runs once the output ports feeding it are
/// filled, and output nodes score and decode their outputs.
///
/// Fields:
/// * nodes: Every node of the graph, keyed by its ID.
/// * order: The node IDs in an order where every node comes after the nodes feeding it, ties
///   going to the node added to the designer first.
/// * input_nodes: The IDs of the nodes that read data sheet rows, in run order.
/// * output_nodes: The IDs of the nodes that predict data sheet columns, in run order, so their
///   predictions and scores always come in the same order.
#[derive(Getters, Debug)]
pub struct GraphModel {
    #[getset(get = "pub")]
    nodes: HashMap<Uuid, GraphNode>,
    #[getset(get = "pub")]
    order: Vec<Uuid>,
    #[getset(get = "pub")]
    input_nodes: Vec<Uuid>,
    #[getset(get = "pub")]
    output_nodes: Vec<Uuid>
}

/// A created node of a [`GraphModel`] and the output ports feeding it.
///
/// Fields:
/// * node: The node.
/// * node_type: The stable ID of the node's registered type.
/// * params: Every setting the node was created with, kept so its ports can be listed again.
/// * inputs: The output ports feeding each of the node's input ports, keyed by input port, in the
///   order they are joined side by side.
#[derive(Getters, Debug)]
pub struct GraphNode {
    #[getset(get = "pub")]
    node: Box<dyn ModelNode>,
    #[getset(get = "pub")]
    node_type: &'static str,
    #[getset(get = "pub")]
    params: Params,
    #[getset(get = "pub")]
    inputs: HashMap<&'static str, Vec<ModelPort>>
}

/// An output port of a node in a [`GraphModel`].
///
/// Fields:
/// * node: The ID of the node.
/// * port: The name of the output port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelPort {
    pub node: Uuid,
    pub port: &'static str
}

/// The rows of a data sheet encoded for a [`GraphModel`], reused across epochs.
///
/// Fields:
/// * rows: Number of data sheet rows encoded.
/// * inputs: Every input node's encoded output ports, keyed by node ID.
/// * targets: Every output node's encoded expected values, keyed by node ID.
#[derive(Getters, Clone, Debug)]
pub struct EncodedGraphSheet {
    #[getset(get = "pub")]
    rows: usize,
    #[getset(get = "pub")]
    inputs: NodeOutputs,
    #[getset(get = "pub")]
    targets: HashMap<Uuid, Array2<f32>>
}

/// The saved form of a [`GraphModel`].  Maps are sorted so the same model always saves the same
/// text.
///
/// Fields:
/// * order: The run order.
/// * nodes: Every node, keyed by ID.
#[derive(Serialize, Deserialize)]
struct SavedModel {
    order: Vec<Uuid>,
    nodes: BTreeMap<Uuid, SavedNode>
}

/// The saved form of a [`GraphNode`], with owned port and param names.
///
/// Fields:
/// * node_type: The stable ID of the node's registered type.
/// * params: Every setting the node was created with.
/// * inputs: The output ports feeding each input port, keyed by input port, in join order.
/// * node: The node itself, saved by typetag under its type's name.
#[derive(Serialize, Deserialize)]
struct SavedNode {
    node_type: String,
    params: BTreeMap<String, DataStorage>,
    #[serde(deserialize_with = "port_sources")]
    inputs: BTreeMap<String, Vec<SavedPort>>,
    node: Value
}

/// The saved form of a [`ModelPort`].
///
/// Fields:
/// * node: The ID of the node.
/// * port: The name of the output port.
#[derive(Serialize, Deserialize)]
struct SavedPort {
    node: Uuid,
    port: String
}

/// One node's arrays, keyed by port.
type PortArrays = HashMap<&'static str, Array2<f32>>;

/// Every node's output ports for one batch, keyed by node ID.
type NodeOutputs = HashMap<Uuid, PortArrays>;

impl GraphNode {
    /// Pairs a created node with its type, params, and the output ports feeding it.
    pub(crate) fn new(
        node: Box<dyn ModelNode>,
        node_type: &'static str,
        params: Params,
        inputs: HashMap<&'static str, Vec<ModelPort>>
    ) -> Self {
        Self { node, node_type, params, inputs }
    }

    /// This node in its saved form.
    fn save(&self) -> anyhow::Result<SavedNode> {
        Ok(SavedNode {
            node_type: self.node_type.to_string(),
            params: self.params
                .iter()
                .map(|(name, value)| (name.to_string(), value.clone()))
                .collect(),
            inputs: self.inputs
                .iter()
                .map(|(port, sources)| {
                    let sources = sources
                        .iter()
                        .map(|source| SavedPort { node: source.node, port: source.port.to_string() })
                        .collect();
                    (port.to_string(), sources)
                })
                .collect(),
            node: serde_json::to_value(&self.node)?
        })
    }

    /// Restores a saved node, looking its port and param names back up through its node type and
    /// the already restored nodes feeding it.
    fn restore(saved: SavedNode, restored: &HashMap<Uuid, GraphNode>) -> anyhow::Result<Self> {
        let node_type = node_type(&saved.node_type)?;
        let found_type = saved.node
            .get("type")
            .and_then(Value::as_str)
            .context("the saved node has no type")?;
        anyhow::ensure!(
            found_type == node_type.name,
            "the node is saved as a {found_type} but listed as a {}", node_type.name
        );
        let params = static_params(node_type, &saved.params.into_iter().collect())?;

        // the saved connections must be exactly the node type's input ports
        let available_inputs = (node_type.inputs)(&params).context("failed to list its input ports")?;
        if let Some(port) = saved.inputs.keys().find(|port| !available_inputs.contains_key(port.as_str())) {
            anyhow::bail!("it has no input port {port}");
        }
        let mut ports = available_inputs
            .into_keys()
            .collect::<Vec<_>>();
        ports.sort();

        // point every input port at the restored output ports feeding it
        let mut inputs = HashMap::with_capacity(ports.len());
        for port in ports {
            let saved_sources = saved.inputs
                .get(port)
                .filter(|sources| !sources.is_empty())
                .with_context(|| format!("input port {port} is not connected"))?;
            let mut sources = Vec::with_capacity(saved_sources.len());
            for source in saved_sources {
                let source_node = restored
                    .get(&source.node)
                    .with_context(|| format!("node {} is missing or does not run before it", source.node))?;
                let source_port = *source_node.node
                    .output_sizes()
                    .get_key_value(source.port.as_str())
                    .with_context(|| format!("{} has no output port {}", source_node.describe(source.node), source.port))?
                    .0;
                sources.push(ModelPort { node: source.node, port: source_port });
            }
            inputs.insert(port, sources);
        }

        let node = serde_json::from_value::<Box<dyn ModelNode>>(saved.node).context("failed to read the node")?;
        Ok(Self::new(node, node_type.name, params, inputs))
    }

    /// A readable name for this node, whose ID is `id`, such as `Weights node 3f2a9c1e`.
    pub fn describe(&self, id: Uuid) -> String {
        describe_node(id, self.node_type)
    }
}

impl EncodedGraphSheet {
    /// Picks out the given rows of every input and target, in the given order.
    fn select(&self, rows: &[usize]) -> Self {
        let inputs = self.inputs
            .iter()
            .map(|(id, ports)| {
                let ports = ports
                    .iter()
                    .map(|(port, array)| (*port, array.select(Axis(0), rows)))
                    .collect();
                (*id, ports)
            })
            .collect();
        let targets = self.targets
            .iter()
            .map(|(id, array)| (*id, array.select(Axis(0), rows)))
            .collect();

        Self { rows: rows.len(), inputs, targets }
    }
}

impl GraphModel {
    /// Wraps created nodes in their run order and finds the input and output nodes.
    pub(crate) fn new(nodes: HashMap<Uuid, GraphNode>, order: Vec<Uuid>) -> anyhow::Result<Self> {
        let find = |is_kind: fn(&dyn ModelNode) -> bool| {
            order
                .iter()
                .filter(|id| nodes
                    .get(*id)
                    .is_some_and(|node| is_kind(node.node.as_ref())))
                .copied()
                .collect::<Vec<_>>()
        };
        let input_nodes = find(|node| node.as_input_node().is_some());
        let output_nodes = find(|node| node.as_output_node().is_some());
        anyhow::ensure!(!input_nodes.is_empty(), "graph has no input nodes");
        anyhow::ensure!(!output_nodes.is_empty(), "graph has no output nodes");

        Ok(Self { nodes, order, input_nodes, output_nodes })
    }

    /// Reads a graph model from json written by `serialize`, ready to predict or keep training.
    ///
    /// # Errors
    /// * `json` is not json, not a graph model, or from a newer version, see `check_format`.
    /// * A node's type is no longer registered, or does not match how the node was saved.
    /// * A connection names a missing node or port, or the run order puts a node before the
    ///   nodes feeding it.
    /// * The graph has no input or output nodes.
    pub fn deserialize(json: &str) -> anyhow::Result<Self> {
        let saved = serde_json::from_str::<Value>(json).context("the file is not valid json")?;
        check_format(&saved, MODEL_FORMAT, MODEL_VERSION)?;
        let SavedModel { order, nodes: mut saved_nodes } = serde_json::from_value(saved).context("the file is not a valid graph model")?;

        // restore in run order so every node's sources are restored before it
        let mut nodes = HashMap::with_capacity(saved_nodes.len());
        for id in &order {
            let saved_node = saved_nodes
                .remove(id)
                .with_context(|| format!("node {id} is in the run order twice or was not saved"))?;
            let name = describe_node(*id, &saved_node.node_type);
            let node = GraphNode::restore(saved_node, &nodes).with_context(|| format!("cannot load {name}"))?;
            nodes.insert(*id, node);
        }
        if let Some(id) = saved_nodes.keys().next() {
            anyhow::bail!("node {id} is saved but not in the run order");
        }

        Self::new(nodes, order)
    }

    /// Writes this model as json, marked with its format and version, to be read back by
    /// `deserialize`.  Gradients part way through a batch are not saved.
    ///
    /// # Errors
    /// * A node cannot be written as json.
    pub fn serialize(&self) -> anyhow::Result<String> {
        let nodes = self.nodes
            .iter()
            .map(|(id, node)| Ok((*id, node.save().with_context(|| format!("cannot save {}", node.describe(*id)))?)))
            .collect::<anyhow::Result<BTreeMap<_, _>>>()?;
        let mut saved = serde_json::to_value(SavedModel { order: self.order.clone(), nodes })?;
        mark_format(&mut saved, MODEL_FORMAT, MODEL_VERSION)?;
        Ok(serde_json::to_string(&saved)?)
    }

    /// Encodes the inputs and expected outputs of every row of a data sheet.
    ///
    /// # Errors
    /// * `data` has no rows or a row cannot be encoded.
    pub fn encode(&self, data: &DataSheet) -> anyhow::Result<EncodedGraphSheet> {
        let rows = data
            .iter()
            .collect::<Vec<_>>();
        anyhow::ensure!(!rows.is_empty(), "no rows to encode");

        // expected values for every output node
        let mut targets = HashMap::with_capacity(self.output_nodes.len());
        for id in &self.output_nodes {
            let encoded = self
                .output_node(id)?
                .encode_targets(&rows)
                .with_context(|| format!("failed to encode targets for {}", self.describe(id)))?;
            targets.insert(*id, encoded);
        }

        Ok(EncodedGraphSheet { rows: rows.len(), inputs: self.encode_inputs(&rows)?, targets })
    }

    /// Predicts every output column of a data sheet row, each paired with its column index.
    ///
    /// # Errors
    /// * The row cannot be encoded, a node fails to run, or an output cannot be decoded.
    pub fn predict(&self, row: &[DataStorage]) -> anyhow::Result<Vec<(usize, DataStorage)>> {
        let outputs = self.forward(&self.encode_inputs(&[row])?)?;

        let mut predictions = Vec::new();
        for id in &self.output_nodes {
            let decoded = self
                .output_node(id)?
                .decode_outputs(&views(node_outputs(&outputs, id)?))?
                .into_iter()
                .next()
                .with_context(|| format!("{} gave no prediction for the row", self.describe(id)))?;
            predictions.extend(decoded);
        }
        Ok(predictions)
    }

    /// Trains one epoch over every row of a data sheet, giving the average loss.
    ///
    /// # Errors
    /// * The rows cannot be encoded or training fails, see `train_encoded`.
    pub fn train(&mut self, data: &DataSheet, learning_rate: f32, batch_size: usize) -> anyhow::Result<f32> {
        let encoded = self.encode(data)?;
        self.train_encoded(&encoded, learning_rate, batch_size)
    }

    /// Trains one epoch over shuffled batches of encoded rows, stepping every node once per
    /// batch, and gives the average loss.
    ///
    /// # Errors
    /// * `data` has no rows or `batch_size` is 0.
    /// * A node fails to run forwards or backwards, or to step.
    pub fn train_encoded(
        &mut self,
        data: &EncodedGraphSheet,
        learning_rate: f32,
        batch_size: usize
    ) -> anyhow::Result<f32> {
        anyhow::ensure!(data.rows > 0, "no rows to train on");
        anyhow::ensure!(batch_size > 0, "batch size must be at least 1");

        let mut order = (0 .. data.rows).collect::<Vec<_>>();
        order.shuffle(&mut rand::thread_rng());

        let mut total_loss = 0.0;
        for batch in order.chunks(batch_size) {
            total_loss += self.train_batch(&data.select(batch), learning_rate)?;
        }
        Ok(total_loss / data.rows as f32)
    }

    /// Trains this model until its loss stops improving, printing progress every 100 epochs and
    /// the final loss, scores, and training time when it stops.
    ///
    /// # Errors
    /// * Training fails, see `train_with_progress`.
    pub fn train_until_stop_improvement(
        &mut self,
        data: &DataSheet,
        learning_rate: f32,
        batch_size: usize,
        min_req_improve: f32,
        max_epoch_no_improve: u32
    ) -> anyhow::Result<()> {
        let summary = self.train_with_progress(
            data,
            learning_rate,
            batch_size,
            min_req_improve,
            max_epoch_no_improve,
            100,
            &AtomicBool::new(false),
            |progress| println!("Epoch {}:  Loss {:.4}  {}", progress.epoch, progress.loss, progress.evaluation)
        )?;
        println!(
            "Stopped at epoch {}: loss plateaued at {:.4}, {}, training took {} ms",
            summary.epochs, summary.best_loss, summary.evaluation, summary.duration.as_millis()
        );
        Ok(())
    }

    /// Trains this model until its loss stops improving, reporting progress as it goes.
    ///
    /// Runs epochs until `max_epoch_no_improve` epochs in a row fail to lower the best loss by at
    /// least the `min_req_improve` fraction, or until `stop` is set.  `stop` is checked after
    /// every epoch, keeping what was learned so far.  Every `report_every` epochs (0 never) the
    /// model is scored on the training rows and `on_progress` is called with the scores.
    ///
    /// # Errors
    /// * The rows cannot be encoded, an epoch fails, or the model cannot be scored.
    #[allow(clippy::too_many_arguments)]
    pub fn train_with_progress(
        &mut self,
        data: &DataSheet,
        learning_rate: f32,
        batch_size: usize,
        min_req_improve: f32,
        max_epoch_no_improve: u32,
        report_every: u32,
        stop: &AtomicBool,
        mut on_progress: impl FnMut(&TrainingProgress)
    ) -> anyhow::Result<TrainingSummary> {
        let start_time = Instant::now();
        let encoded = self.encode(data)?;
        let mut best_loss = f32::INFINITY;
        let mut epochs_without_improvement = 0;
        let mut epoch = 0;

        loop {
            let loss = self.train_encoded(&encoded, learning_rate, batch_size)?;
            epoch += 1;

            // only a big enough drop resets the count of epochs without improvement
            if loss < best_loss * (1.0 - min_req_improve) {
                best_loss = loss;
                epochs_without_improvement = 0;
            } else {
                epochs_without_improvement += 1;
            }

            // report progress every few epochs
            if report_every > 0 && epoch % report_every == 0 {
                on_progress(&TrainingProgress {
                    epoch,
                    loss,
                    best_loss,
                    evaluation: self.evaluate_encoded(&encoded)?,
                    elapsed: start_time.elapsed()
                });
            }

            // stop and summarize once the loss has plateaued or a stop was asked for
            let stopped = stop.load(Ordering::Relaxed);
            if stopped || epochs_without_improvement >= max_epoch_no_improve {
                return Ok(TrainingSummary {
                    epochs: epoch,
                    stopped,
                    best_loss,
                    evaluation: self.evaluate_encoded(&encoded)?,
                    duration: start_time.elapsed()
                });
            }
        }
    }

    /// Scores every output column of a data sheet's rows, output node by output node.
    ///
    /// # Errors
    /// * The rows cannot be encoded or scored, see `evaluate_encoded`.
    pub fn evaluate(&self, data: &DataSheet) -> anyhow::Result<Evaluation> {
        self.evaluate_encoded(&self.encode(data)?)
    }

    /// Scores every output column of encoded rows, output node by output node.
    ///
    /// # Errors
    /// * `data` has no rows or is missing an output node's targets.
    /// * A node fails to run or an output node cannot score its outputs.
    pub fn evaluate_encoded(&self, data: &EncodedGraphSheet) -> anyhow::Result<Evaluation> {
        anyhow::ensure!(data.rows > 0, "no rows to evaluate");

        let outputs = self.forward(&data.inputs)?;
        let mut scores = Vec::new();
        for id in &self.output_nodes {
            let targets = data
                .targets
                .get(id)
                .with_context(|| format!("no targets for {}", self.describe(id)))?;
            let node_scores = self
                .output_node(id)?
                .evaluate(&views(node_outputs(&outputs, id)?), targets.view())
                .with_context(|| format!("failed to score {}", self.describe(id)))?;
            scores.extend(node_scores);
        }
        Ok(Evaluation::new(scores))
    }

    /// Runs one batch forward and backward, then steps every node.  Gives the batch's summed loss.
    fn train_batch(&mut self, batch: &EncodedGraphSheet, learning_rate: f32) -> anyhow::Result<f32> {
        let outputs = self.forward(&batch.inputs)?;

        // every output node scores its outputs against the expected values
        let mut loss = 0.0;
        let mut grads = NodeOutputs::with_capacity(self.nodes.len());
        for id in &self.output_nodes {
            let targets = batch
                .targets
                .get(id)
                .with_context(|| format!("no targets for {}", self.describe(id)))?;
            let (node_loss, node_grads) = self
                .output_node(id)?
                .output_loss(&views(node_outputs(&outputs, id)?), targets.view())
                .with_context(|| format!("failed to score {}", self.describe(id)))?;
            loss += node_loss;
            grads.insert(*id, node_grads);
        }

        // backward in reverse run order, so every gradient reaching a node is summed before it runs
        for id in self.order.iter().rev() {
            let own_outputs = node_outputs(&outputs, id)?;

            // output ports nothing trains from get a zero gradient
            let mut grad = grads
                .remove(id)
                .unwrap_or_default();
            for (port, output) in own_outputs {
                grad.entry(*port).or_insert_with(|| Array2::zeros(output.raw_dim()));
            }

            let node = self
                .nodes
                .get_mut(id)
                .with_context(|| format!("node {id} is missing"))?;
            let input_grads = node.node
                .backward(&cow_views(&port_inputs(&node.inputs, &outputs)?), &views(own_outputs), &views(&grad))
                .with_context(|| format!("backward pass failed at {}", node.describe(*id)))?;

            // split each input port's gradient into its sources' columns and hand each part to
            // the output port it came from, summing where one output port feeds several places
            let mut input_grads = input_grads
                .into_iter()
                .collect::<Vec<_>>();
            input_grads.sort_by_key(|(port, _)| *port);
            for (port, input_grad) in input_grads {
                let sources = node.inputs
                    .get(port)
                    .with_context(|| format!("{} gave a gradient for unknown input port {port}", node.describe(*id)))?;
                let mut offset = 0;
                for source in sources {
                    let width = source_output(&outputs, source)?.ncols();
                    let part = input_grad.slice(s![.., offset .. offset + width]);
                    let source_grads = grads.entry(source.node).or_default();
                    match source_grads.get_mut(source.port) {
                        Some(total) => *total += &part,
                        None => { source_grads.insert(source.port, part.to_owned()); }
                    }
                    offset += width;
                }
            }
        }

        // step every node once per batch
        let n = batch.rows as f32;
        for (id, node) in &mut self.nodes {
            node.node
                .training_step(learning_rate, n)
                .with_context(|| format!("failed to step {}", node.describe(*id)))?;
        }
        Ok(loss)
    }

    /// Encodes data sheet rows for every input node.
    fn encode_inputs(&self, rows: &[&[DataStorage]]) -> anyhow::Result<NodeOutputs> {
        let mut inputs = NodeOutputs::with_capacity(self.input_nodes.len());
        for id in &self.input_nodes {
            let encoded = self
                .input_node(id)?
                .encode_inputs(rows)
                .with_context(|| format!("failed to encode inputs for {}", self.describe(id)))?;
            inputs.insert(*id, encoded);
        }
        Ok(inputs)
    }

    /// Runs encoded inputs through the graph in run order and gives every node's output ports.
    fn forward(&self, inputs: &NodeOutputs) -> anyhow::Result<NodeOutputs> {
        let mut outputs = NodeOutputs::with_capacity(self.nodes.len());
        for id in &self.order {
            let ports = match inputs.get(id) {
                Some(encoded) => encoded.clone(),
                None => {
                    let node = self.node(id)?;
                    node.node
                        .forward(&cow_views(&port_inputs(&node.inputs, &outputs)?))
                        .with_context(|| format!("forward pass failed at {}", self.describe(id)))?
                }
            };
            outputs.insert(*id, ports);
        }
        Ok(outputs)
    }

    /// A readable name for a node, such as `Weights node "hidden"`, used in errors.
    pub fn describe(&self, id: &Uuid) -> String {
        match self.nodes.get(id) {
            Some(node) => node.describe(*id),
            None => format!("missing node {id}")
        }
    }

    /// The node with the given ID.
    fn node(&self, id: &Uuid) -> anyhow::Result<&GraphNode> {
        self.nodes
            .get(id)
            .with_context(|| format!("node {id} is missing"))
    }

    /// The input node with the given ID.
    fn input_node(&self, id: &Uuid) -> anyhow::Result<&dyn InputNode> {
        self.node(id)?
            .node
            .as_input_node()
            .with_context(|| format!("{} is not an input node", self.describe(id)))
    }

    /// The output node with the given ID.
    fn output_node(&self, id: &Uuid) -> anyhow::Result<&dyn OutputNode> {
        self.node(id)?
            .node
            .as_output_node()
            .with_context(|| format!("{} is not an output node", self.describe(id)))
    }
}

/// A node's output ports from a batch's outputs.
fn node_outputs<'a>(outputs: &'a NodeOutputs, id: &Uuid) -> anyhow::Result<&'a PortArrays> {
    outputs
        .get(id)
        .with_context(|| format!("node {id} was not run before it was needed"))
}

/// Views of every array of a node's ports.
fn views(ports: &PortArrays) -> HashMap<&'static str, ArrayView2<'_, f32>> {
    ports
        .iter()
        .map(|(port, array)| (*port, array.view()))
        .collect()
}

/// Views of borrowed or joined port arrays.
fn cow_views<'a>(ports: &'a HashMap<&'static str, CowArray<'_, f32, Ix2>>) -> HashMap<&'static str, ArrayView2<'a, f32>> {
    ports
        .iter()
        .map(|(port, array)| (*port, array.view()))
        .collect()
}

/// The array an output port gave for a batch.
fn source_output<'a>(outputs: &'a NodeOutputs, source: &ModelPort) -> anyhow::Result<&'a Array2<f32>> {
    node_outputs(outputs, &source.node)?
        .get(source.port)
        .with_context(|| format!("node {} has no output port {}", source.node, source.port))
}

/// What each of a node's input ports sees: its sources' outputs joined side by side in connection
/// order.  A port with a single source borrows it rather than copying.
fn port_inputs<'a>(
    sources: &HashMap<&'static str, Vec<ModelPort>>,
    outputs: &'a NodeOutputs
) -> anyhow::Result<HashMap<&'static str, CowArray<'a, f32, Ix2>>> {
    sources
        .iter()
        .map(|(port, port_sources)| {
            let joined = match port_sources.as_slice() {
                [source] => source_output(outputs, source)?
                    .view()
                    .into(),
                many => {
                    let views = many
                        .iter()
                        .map(|source| source_output(outputs, source).map(Array2::view))
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    ndarray::concatenate(Axis(1), &views)
                        .with_context(|| format!("sources of input port {port} have different row counts"))?
                        .into()
                }
            };
            Ok((*port, joined))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{
        data::{DataType, DesignSchema, SchemaEntry},
        designer::ModelDesigner,
        graph::designer::{GraphDesigner, tests::{hidden_layer_graph, joined_branches_graph, sheet}},
        layers::{input_schema::InputSchema, output_schema::OutputSchema, weights::Weights}
    };

    /// The hidden layer graph built from the test sheet, trained for a few epochs.
    fn trained_model() -> anyhow::Result<(GraphModel, DataSheet)> {
        let sheet = sheet()?;
        let (designer, _) = hidden_layer_graph()?;
        let mut model = designer.build(&sheet)?;

        let encoded = model.encode(&sheet)?;
        for _ in 0 .. 20 {
            model.train_encoded(&encoded, 0.05, 4)?;
        }
        Ok((model, sheet))
    }

    #[test]
    fn trained_models_are_the_same_after_loading() -> anyhow::Result<()> {
        let (model, sheet) = trained_model()?;

        let saved = model.serialize()?;
        let loaded = GraphModel::deserialize(&saved)?;

        assert_eq!(loaded.serialize()?, saved);
        assert_eq!(loaded.order(), model.order());
        assert_eq!(loaded.evaluate(&sheet)?, model.evaluate(&sheet)?);
        for row in sheet.iter() {
            assert_eq!(loaded.predict(row)?, model.predict(row)?);
        }
        Ok(())
    }

    #[test]
    fn node_types_survive_loading() -> anyhow::Result<()> {
        let (model, _) = trained_model()?;

        let loaded = GraphModel::deserialize(&model.serialize()?)?;

        for id in model.order() {
            assert_eq!(loaded.nodes()[id].node_type(), model.nodes()[id].node_type());
        }
        Ok(())
    }

    #[test]
    fn files_saved_with_labels_still_load() -> anyhow::Result<()> {
        let (model, sheet) = trained_model()?;
        let (designer, _) = hidden_layer_graph()?;
        let label = |saved: &str| -> anyhow::Result<String> {
            let mut saved = serde_json::from_str::<Value>(saved)?;
            let nodes = saved["nodes"]
                .as_object_mut()
                .context("saved nodes are not a map")?;
            for node in nodes.values_mut() {
                node["label"] = "old name".into();
            }
            Ok(saved.to_string())
        };

        let loaded = GraphModel::deserialize(&label(&model.serialize()?)?)?;
        let loaded_designer = GraphDesigner::deserialize(&label(&designer.serialize()?)?)?;

        // the labels are dropped, so saving gives back the files from before they were added
        assert_eq!(loaded.serialize()?, model.serialize()?);
        assert_eq!(loaded.evaluate(&sheet)?, model.evaluate(&sheet)?);
        assert_eq!(loaded_designer.serialize()?, designer.serialize()?);
        Ok(())
    }

    #[test]
    fn loaded_models_keep_training() -> anyhow::Result<()> {
        let (model, sheet) = trained_model()?;
        let mut loaded = GraphModel::deserialize(&model.serialize()?)?;

        let loss = loaded.train(&sheet, 0.05, 4)?;

        assert!(loss.is_finite());
        Ok(())
    }

    #[test]
    fn old_layer_models_are_rejected_clearly() -> anyhow::Result<()> {
        let mut designer = ModelDesigner::new()
            .add_layer(InputSchema::new())?
            .add_layer(Weights::random(2, 0.0))?
            .add_layer(OutputSchema::new())?;
        let sheet = sheet()?;
        designer.set_schema(DesignSchema {
            inputs: vec![SchemaEntry { name: "x".into(), data_type: DataType::Decimal }],
            outputs: vec![SchemaEntry { name: "label".into(), data_type: DataType::Enum }]
        });
        let old = serde_json::to_string(&designer.build(&sheet)?)?;

        let error = GraphModel::deserialize(&old).expect_err("old layer model loaded as a graph");

        assert!(format!("{error:#}").contains("old layer based"), "{error:#}");
        Ok(())
    }

    #[test]
    fn newer_versions_are_rejected() -> anyhow::Result<()> {
        let (model, _) = trained_model()?;
        let mut saved = serde_json::from_str::<Value>(&model.serialize()?)?;
        saved["version"] = (MODEL_VERSION + 1).into();

        let error = GraphModel::deserialize(&saved.to_string()).expect_err("newer version loaded");

        assert!(format!("{error:#}").contains(&format!("version {}", MODEL_VERSION + 1)), "{error:#}");
        Ok(())
    }

    #[test]
    fn designs_are_not_models() -> anyhow::Result<()> {
        let (designer, _) = hidden_layer_graph()?;

        let error = GraphModel::deserialize(&designer.serialize()?).expect_err("design loaded as a model");

        assert!(format!("{error:#}").contains("tutor-graph-designer"), "{error:#}");
        Ok(())
    }

    #[test]
    fn run_orders_with_a_node_before_its_inputs_are_rejected() -> anyhow::Result<()> {
        let (model, _) = trained_model()?;
        let mut saved = serde_json::from_str::<Value>(&model.serialize()?)?;
        let order = saved["order"]
            .as_array_mut()
            .context("saved order is not a list")?;
        order.swap(0, 1);

        let error = GraphModel::deserialize(&saved.to_string()).expect_err("out of order model loaded");

        assert!(format!("{error:#}").contains("does not run before it"), "{error:#}");
        Ok(())
    }

    #[test]
    fn nodes_missing_from_the_run_order_are_rejected() -> anyhow::Result<()> {
        let (model, _) = trained_model()?;
        let mut saved = serde_json::from_str::<Value>(&model.serialize()?)?;
        saved["order"]
            .as_array_mut()
            .context("saved order is not a list")?
            .pop();

        assert!(GraphModel::deserialize(&saved.to_string()).is_err());
        Ok(())
    }

    #[test]
    fn designs_round_trip_and_still_build() -> anyhow::Result<()> {
        let (designer, ids) = hidden_layer_graph()?;

        let saved = designer.serialize()?;
        let mut loaded = GraphDesigner::deserialize(&saved)?;

        assert_eq!(loaded.serialize()?, saved);
        assert_eq!(loaded.describe(ids[1]), designer.describe(ids[1]));
        loaded.build(&sheet()?)?;

        // nodes added after loading rank after every loaded node
        let added = loaded.add_node("Weights")?;
        let highest_loaded = ids
            .iter()
            .map(|id| loaded.nodes()[id].rank())
            .max();
        assert!(Some(loaded.nodes()[&added].rank()) > highest_loaded);
        Ok(())
    }

    #[test]
    fn designs_with_unregistered_node_types_are_rejected() -> anyhow::Result<()> {
        let (designer, ids) = hidden_layer_graph()?;
        let mut saved = serde_json::from_str::<Value>(&designer.serialize()?)?;
        saved["nodes"][ids[2].to_string()]["node_type"] = "NotANode".into();

        let error = GraphDesigner::deserialize(&saved.to_string()).expect_err("unknown node type loaded");

        assert!(format!("{error:#}").contains("no node type named NotANode"), "{error:#}");
        Ok(())
    }

    /// Rewrites a saved graph as version 1, where every input port has exactly one source.
    fn as_version_1(saved: &str) -> anyhow::Result<String> {
        let mut saved = serde_json::from_str::<Value>(saved)?;
        saved["version"] = 1.into();
        let nodes = saved["nodes"]
            .as_object_mut()
            .context("saved nodes are not a map")?;
        for node in nodes.values_mut() {
            let inputs = node["inputs"]
                .as_object_mut()
                .context("saved inputs are not a map")?;
            for sources in inputs.values_mut() {
                let [source] = sources
                    .as_array()
                    .context("saved sources are not a list")?
                    .as_slice() else { anyhow::bail!("expected one source but got {sources}") };
                *sources = source.clone();
            }
        }
        Ok(saved.to_string())
    }

    #[test]
    fn version_1_models_and_designs_still_load() -> anyhow::Result<()> {
        let (model, _) = trained_model()?;
        let (designer, _) = hidden_layer_graph()?;

        let loaded = GraphModel::deserialize(&as_version_1(&model.serialize()?)?)?;
        let loaded_designer = GraphDesigner::deserialize(&as_version_1(&designer.serialize()?)?)?;

        assert_eq!(loaded.serialize()?, model.serialize()?);
        assert_eq!(loaded_designer.serialize()?, designer.serialize()?);
        Ok(())
    }

    #[test]
    fn joined_models_are_the_same_after_loading() -> anyhow::Result<()> {
        let sheet = sheet()?;
        let (designer, [_, _, joined]) = joined_branches_graph()?;
        let mut model = GraphDesigner::deserialize(&designer.serialize()?)?.build(&sheet)?;
        model.train(&sheet, 0.05, 4)?;

        let loaded = GraphModel::deserialize(&model.serialize()?)?;

        assert_eq!(loaded.nodes()[&joined].inputs(), model.nodes()[&joined].inputs());
        assert_eq!(loaded.evaluate(&sheet)?, model.evaluate(&sheet)?);
        for row in sheet.iter() {
            assert_eq!(loaded.predict(row)?, model.predict(row)?);
        }
        Ok(())
    }

    #[test]
    fn training_stops_after_the_epoch_a_stop_is_asked_in() -> anyhow::Result<()> {
        let (mut model, sheet) = trained_model()?;
        let mut reports = Vec::new();

        let summary = model.train_with_progress(
            &sheet, 0.05, 4, 1e-4, 1000, 1, &AtomicBool::new(true), |progress| reports.push(progress.epoch)
        )?;

        assert!(summary.stopped);
        assert_eq!(summary.epochs, 1);
        assert_eq!(reports, vec![1]);
        assert_eq!(summary.evaluation, model.evaluate(&sheet)?);
        Ok(())
    }

    #[test]
    fn training_runs_until_the_loss_plateaus() -> anyhow::Result<()> {
        let (mut model, sheet) = trained_model()?;
        let mut reports = 0;

        let summary = model.train_with_progress(
            &sheet, 0.05, 4, 1e-4, 20, 10, &AtomicBool::new(false), |_| reports += 1
        )?;

        assert!(!summary.stopped);
        assert!(summary.epochs >= 20);
        assert_eq!(reports, summary.epochs / 10);
        assert!(summary.best_loss.is_finite());
        Ok(())
    }
}
