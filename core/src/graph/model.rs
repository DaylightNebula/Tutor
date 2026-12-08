use std::collections::LinkedList;

use ahash::HashMap;
use anyhow::Context;
use ndarray::{Array1, Array2, ArrayView2, Axis};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    data::{DataSheet, DataStorage}, graph::{Graph, design::DesignGraph}, nodes::{InputSize, ModelNode, Params, registry::NodeType}
};

#[derive(Serialize, Deserialize, Clone)]
pub struct ModelGraph(Graph<Box<dyn ModelNode>, Uuid>);

/// The `(inputs, outputs)` every node saw in a forward pass, keyed by node then port.
pub type ForwardTrace = HashMap<Uuid, (HashMap<Uuid, Array2<f32>>, HashMap<Uuid, Array2<f32>>)>;

impl ModelGraph {
    /// Builds a model graph from a design, keeping every node's ID and link.
    pub fn from_design_graph(design: &DesignGraph, sample_data: &DataSheet) -> anyhow::Result<Self> {
        // gather each node's incoming links as (input port, from node, from output port)
        let mut incoming: HashMap<Uuid, Vec<(Uuid, Uuid, Uuid)>> = HashMap::default();
        for (&from, node) in &design.nodes {
            for (&from_port, &(to, to_port)) in &node.outgoing_links {
                incoming
                    .entry(to)
                    .or_default()
                    .push((to_port, from, from_port));
            }
        }

        // order nodes so every node comes after the nodes feeding it
        let mut waiting_on: HashMap<Uuid, usize> = design.nodes
            .keys()
            .map(|id| (*id, incoming.get(id).map_or(0, Vec::len)))
            .collect();
        let mut ready: Vec<Uuid> = waiting_on
            .iter()
            .filter(|(_, count)| **count == 0)
            .map(|(id, _)| *id)
            .collect();
        let mut order = Vec::with_capacity(design.nodes.len());
        while let Some(id) = ready.pop() {
            order.push(id);
            for &(to, _) in design.nodes[&id].outgoing_links.values() {
                let count = waiting_on
                    .get_mut(&to)
                    .context("a link points to a node missing from the design")?;
                *count -= 1;
                if *count == 0 { ready.push(to) }
            }
        }
        anyhow::ensure!(order.len() == design.nodes.len(), "the design has a cycle");

        // create each node from the widths of the output ports feeding it
        let mut graph = Graph { nodes: HashMap::default(), type_lookup: HashMap::default() };
        let mut output_widths: HashMap<(Uuid, Uuid), usize> = HashMap::default();
        for id in order {
            let design_node = &design.nodes[&id];
            let node_type = NodeType::find(design_node.id())?;
            let params: Params = design_node
                .params()
                .iter()
                .map(|(param, parameter)| (*param, parameter.default_data().clone()))
                .collect();

            // collect input widths, checking them against the node's input ports
            let input_sizes: HashMap<Uuid, usize> = incoming
                .get(&id)
                .into_iter()
                .flatten()
                .map(|&(to_port, from, from_port)| (to_port, output_widths[&(from, from_port)]))
                .collect();
            for (port, input) in (node_type.inputs)(&params)? {
                let width = *input_sizes
                    .get(&port)
                    .with_context(|| format!("input port \"{}\" of a {} node is not linked", input.display_name(), node_type.display_name))?;
                if let InputSize::Static(size) = input.size() {
                    anyhow::ensure!(width == *size, "input port \"{}\" of a {} node takes width {size}, but is fed width {width}", input.display_name(), node_type.display_name);
                }
            }

            // create the node and record its output widths
            let model_node = (node_type.create)(sample_data, &params, &input_sizes)
                .with_context(|| format!("failed to create a {} node", node_type.display_name))?;
            for (port, output) in (node_type.outputs)(&params, &input_sizes)? {
                let width = match *output.size() {

                    // input nodes only know their width once created, so measure the first sample row
                    0 => {
                        let input = model_node
                            .as_input_node()
                            .with_context(|| format!("output port \"{}\" of a {} node has no known width", output.display_name(), node_type.display_name))?;
                        let column_idx = sample_data.column_idx(input.input_name())?;
                        let row = sample_data
                            .iter()
                            .next()
                            .context("no sample data to measure the input width from")?;
                        input.encode_inputs(&row[column_idx])?.len()
                    }
                    width => width
                };
                output_widths.insert((id, port), width);
            }
            graph.insert_id(id, model_node);
        }

        // copy over every link
        for (&from, node) in &design.nodes {
            for (&from_port, &(to, to_port)) in &node.outgoing_links {
                graph.link(from, from_port, to, to_port)?;
            }
        }

        Ok(Self(graph))
    }

    /// Executes a single pass of the forward pass by executing the open actions.
    /// An action is one output flowing to its next inputs, as `(node, output port, values)`.
    ///
    /// `state` holds the values each node has received so far, keyed by node then input port.
    /// Nodes whose inputs are all filled run, queueing their outputs as the next actions.  Output
    /// nodes end the pass, so their outputs replace their inputs in `state` to be decoded.
    ///
    /// If `trace` is given, every node that runs records its `(inputs, outputs)` there, keyed by
    /// node then port, for the backward pass.
    pub fn forward_pass(
        &self,
        state: &mut HashMap<Uuid, HashMap<Uuid, Array2<f32>>>,
        action_queue: &mut LinkedList<(Uuid, Uuid, Array2<f32>)>,
        mut trace: Option<&mut ForwardTrace>
    ) -> anyhow::Result<()> {
        // deliver every open action to the input it is linked to
        let mut touched = Vec::new();
        for (from, from_port, values) in std::mem::take(action_queue) {
            let node = self.0.nodes
                .get(&from)
                .with_context(|| format!("action from node {from}, which is not in the graph"))?;
            let Some(&(to, to_port)) = node.outgoing_links.get(&from_port)
                else { continue };
            state
                .entry(to)
                .or_default()
                .insert(to_port, values);
            touched.push(to);
        }

        // run every node that now has all of its inputs
        for id in touched {
            let node = self.0.nodes
                .get(&id)
                .with_context(|| format!("link to node {id}, which is not in the graph"))?;
            let linked_inputs = self.0.nodes
                .values()
                .flat_map(|other| other.outgoing_links.values())
                .filter(|(to, _)| *to == id)
                .count();
            if state.get(&id).is_none_or(|inputs| inputs.len() < linked_inputs) { continue }

            // the node has fired, so its inputs are no longer needed
            let Some(inputs) = state.remove(&id)
                else { continue };
            let views: HashMap<Uuid, ArrayView2<f32>> = inputs
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let outputs = node
                .forward(&views)
                .with_context(|| format!("forward pass failed at node {id}"))?;
            if node.as_output_node().is_some() {
                state.insert(id, outputs.clone());
            } else {
                for (port, values) in &outputs {
                    action_queue.push_back((id, *port, values.clone()));
                }
            }
            if let Some(trace) = trace.as_deref_mut() {
                trace.insert(id, (inputs, outputs));
            }
        }

        Ok(())
    }

    /// Execute the entire forward pass of the model graph.
    ///
    /// `inputs` holds one row's values keyed by column name.  Returns each output node's
    /// prediction keyed by the output node's ID.
    pub fn forward(&self, inputs: &HashMap<String, DataStorage>) -> anyhow::Result<HashMap<Uuid, DataStorage>> {
        // encode the row through every input node, queueing it on each linked output port
        let mut action_queue = LinkedList::new();
        for (&id, node) in &self.0.nodes {
            let Some(input) = node.as_input_node()
                else { continue };
            let value = inputs
                .get(input.input_name())
                .with_context(|| format!("no value given for input column \"{}\"", input.input_name()))?;
            let encoded = input
                .encode_inputs(value)?
                .insert_axis(Axis(0));
            for &port in node.outgoing_links.keys() {
                action_queue.push_back((id, port, encoded.clone()));
            }
        }

        // pass values through the graph until nothing is left to run
        let mut state = HashMap::default();
        while !action_queue.is_empty() {
            self.forward_pass(&mut state, &mut action_queue, None)?;
        }

        // decode what every output node gave
        let mut predictions = HashMap::default();
        for (&id, node) in &self.0.nodes {
            let Some(output) = node.as_output_node()
                else { continue };
            let given = state
                .get(&id)
                .and_then(|outputs| outputs.values().next())
                .with_context(|| format!("nothing reached output column \"{}\"", output.output_name()))?;
            predictions.insert(id, output.decode_storage(given.view())?);
        }

        Ok(predictions)
    }

    /// Executes a single pass of the backward pass by executing the open actions.
    /// An action is one gradient flowing back out of an input, as `(node, input port, gradient)`.
    ///
    /// `state` holds the gradients each node has received so far, keyed by node then output
    /// port.  Nodes whose linked outputs all have gradients run their backward, adding to their
    /// gradient totals and queueing their input gradients as the next actions.  `trace` is the
    /// `(inputs, outputs)` each node recorded in the forward pass.
    pub fn backward_pass(
        &mut self,
        trace: &ForwardTrace,
        state: &mut HashMap<Uuid, HashMap<Uuid, Array2<f32>>>,
        action_queue: &mut LinkedList<(Uuid, Uuid, Array2<f32>)>
    ) -> anyhow::Result<()> {
        // deliver every open action to the output linked to its input
        let mut touched = Vec::new();
        for (to, to_port, gradient) in std::mem::take(action_queue) {
            let Some((from, from_port)) = self.0.nodes
                .iter()
                .find_map(|(from, node)| node.outgoing_links
                    .iter()
                    .find(|(_, link)| **link == (to, to_port))
                    .map(|(from_port, _)| (*from, *from_port)))
                else { continue };
            let gradients = state
                .entry(from)
                .or_default();
            match gradients.get_mut(&from_port) {
                Some(total) => *total += &gradient,
                None => { gradients.insert(from_port, gradient); }
            }
            touched.push(from);
        }

        // run every node that now has a gradient for each of its linked outputs
        for id in touched {
            let node = self.0.nodes
                .get_mut(&id)
                .with_context(|| format!("link from node {id}, which is not in the graph"))?;
            if state.get(&id).is_none_or(|gradients| gradients.len() < node.outgoing_links.len()) { continue }
            let Some(mut gradients) = state.remove(&id)
                else { continue };
            let (inputs, outputs) = trace
                .get(&id)
                .with_context(|| format!("node {id} has no forward pass recorded"))?;

            // unlinked outputs did not affect the loss, so their gradient is zero
            for (port, values) in outputs {
                gradients
                    .entry(*port)
                    .or_insert_with(|| Array2::zeros(values.raw_dim()));
            }

            let input_views: HashMap<Uuid, ArrayView2<f32>> = inputs
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let output_views: HashMap<Uuid, ArrayView2<f32>> = outputs
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let gradient_views: HashMap<Uuid, ArrayView2<f32>> = gradients
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let input_gradients = node
                .backward(&input_views, &output_views, &gradient_views)
                .with_context(|| format!("backward pass failed at node {id}"))?;
            for (port, gradient) in input_gradients {
                action_queue.push_back((id, port, gradient));
            }
        }

        Ok(())
    }

    /// Execute the entire backward pass of the model graph for one row.
    ///
    /// Runs a forward pass on `inputs`, compares what reaches each output node against its
    /// column in `targets`, and passes the gradients back to every node's gradient totals.  Both
    /// are keyed by column name.  Call each node's `training_step` afterwards to apply the totals.
    pub fn backward(
        &mut self,
        inputs: &HashMap<String, DataStorage>,
        targets: &HashMap<String, DataStorage>
    ) -> anyhow::Result<()> {
        // encode the row through every input node, queueing it on each linked output port
        let mut action_queue = LinkedList::new();
        for (&id, node) in &self.0.nodes {
            let Some(input) = node.as_input_node()
                else { continue };
            let value = inputs
                .get(input.input_name())
                .with_context(|| format!("no value given for input column \"{}\"", input.input_name()))?;
            let encoded = input
                .encode_inputs(value)?
                .insert_axis(Axis(0));
            for &port in node.outgoing_links.keys() {
                action_queue.push_back((id, port, encoded.clone()));
            }
        }

        // run the forward pass, recording what every node saw
        let mut forward_state = HashMap::default();
        let mut trace = HashMap::default();
        while !action_queue.is_empty() {
            self.forward_pass(&mut forward_state, &mut action_queue, Some(&mut trace))?;
        }

        // start each output node's backward from the miss between its predictions and its target
        let output_ids: Vec<Uuid> = self.0.nodes
            .iter()
            .filter(|(_, node)| node.as_output_node().is_some())
            .map(|(id, _)| *id)
            .collect();
        for id in output_ids {
            let (inputs, outputs) = trace
                .get(&id)
                .with_context(|| format!("nothing reached output node {id}"))?;
            let node = self.0.nodes
                .get_mut(&id)
                .with_context(|| format!("output node {id} is not in the graph"))?;
            let output = node
                .as_output_node()
                .with_context(|| format!("node {id} is not an output node"))?;
            let target = targets
                .get(output.output_name())
                .with_context(|| format!("no target given for output column \"{}\"", output.output_name()))?;
            let target = Array1::from_vec(output.encode_storage(target.clone())?).insert_axis(Axis(0));
            let gradients: HashMap<Uuid, Array2<f32>> = outputs
                .iter()
                .map(|(port, values)| (*port, values - &target))
                .collect();

            let input_views: HashMap<Uuid, ArrayView2<f32>> = inputs
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let output_views: HashMap<Uuid, ArrayView2<f32>> = outputs
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let gradient_views: HashMap<Uuid, ArrayView2<f32>> = gradients
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let input_gradients = node
                .backward(&input_views, &output_views, &gradient_views)
                .with_context(|| format!("backward pass failed at output node {id}"))?;
            for (port, gradient) in input_gradients {
                action_queue.push_back((id, port, gradient));
            }
        }

        // pass gradients back through the graph until nothing is left to run
        let mut backward_state = HashMap::default();
        while !action_queue.is_empty() {
            self.backward_pass(&trace, &mut backward_state, &mut action_queue)?;
        }

        Ok(())
    }
}
