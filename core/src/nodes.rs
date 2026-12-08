use std::fmt::Debug;

use ahash::HashMap;
use derive_more::Constructor;
use getset::Getters;
use ndarray::{Array2, ArrayView2};
use uuid::Uuid;

use crate::{data::{DataSheet, DataStorage}, graph::{GraphNodeTypeId, GraphNodeType}, nodes::{inputs::InputNode, outputs::OutputNode}};

pub mod input_cell;
pub mod inputs;
pub mod output_cell;
pub mod outputs;
pub mod registry;
pub mod weights;
pub mod zero_neg;

/// How wide an input port is.
///
/// Variants:
/// * Inherited: As wide as the output port feeding it.
/// * Static: A fixed width, checked against the output port feeding it when a graph is built.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum InputSize {
    Inherited,
    Static(usize)
}

/// A setting a node type takes, listed by `ModelNodeConstructor::available_params`.
///
/// Fields:
/// * display_name: The name shown to users, such as in the model editor.
/// * default_data: The value used when the setting is not changed.
#[derive(Debug, Clone, Getters, Constructor)]
pub struct Parameter {
    #[getset(get = "pub")]
    display_name: String,
    #[getset(get = "pub")]
    default_data: DataStorage
}

/// An input port a node type has, listed by `ModelNodeConstructor::inputs`.
///
/// Fields:
/// * display_name: The name shown to users, such as in the model editor.
/// * size: How wide the port is.
#[derive(Debug, Clone, Getters, Constructor)]
pub struct AvailableInput {
    #[getset(get = "pub")]
    display_name: String,
    #[getset(get = "pub")]
    size: InputSize
}

/// An output port a node type has, listed by `ModelNodeConstructor::outputs`.
///
/// Fields:
/// * display_name: The name shown to users, such as in the model editor.
/// * size: How wide the port is, 0 if it is only known once the node is created.
#[derive(Debug, Clone, Getters, Constructor)]
pub struct AvailableOutput {
    #[getset(get = "pub")]
    display_name: String,
    #[getset(get = "pub")]
    size: usize
}

/// A node's settings, keyed by param name.
pub type Params = HashMap<Uuid, DataStorage>;

/// Lists a node type's settings and ports and creates nodes of it, used by
/// [`NodeType`](registry::NodeType) so a [`GraphDesigner`](crate::graph::designer::GraphDesigner)
/// can offer, check, and build the node type without knowing it.
pub trait ModelNodeConstructor: GraphNodeType + ModelNode {
    /// Every setting the node type takes, keyed by param name.
    fn available_params() -> HashMap<Uuid, Parameter>;

    /// Every input port a node with `params` has, keyed by port name.
    fn inputs(
        params: &HashMap<Uuid, DataStorage>
    ) -> anyhow::Result<HashMap<Uuid, AvailableInput>>;

    /// Every output port a node with `params` has, keyed by port name, sized from the widths
    /// of the output ports feeding its input ports.
    fn outputs(
        params: &HashMap<Uuid, DataStorage>,
        input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<HashMap<Uuid, AvailableOutput>>;

    /// Creates a node from its params, fitted to the sample data and sized from the widths of
    /// the output ports feeding its input ports.
    fn new(
        sample_data: &DataSheet,
        params: &HashMap<Uuid, DataStorage>,
        input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Self> where Self: Sized;
}

/// One step of a [`GraphModel`](crate::graph::model::GraphModel), turning the arrays on its
/// input ports into arrays on its output ports, one row per data sheet row.  Saved by typetag
/// under its node type's name.
#[typetag::serde(tag = "type")]
pub trait ModelNode: GraphNodeTypeId + Debug + Send {
    /// Runs a batch through the node, giving every output port's array keyed by port.
    fn forward(
        &self,
        inputs: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>>;

    /// Adds the batch's gradients to any running totals and gives dLoss/dInput for every input
    /// port, keyed by port.  `inputs` and `outputs` are those of the forward pass, and
    /// `output_gradient` holds dLoss/dOutput for every output port.
    fn backward(
        &mut self,
        inputs: &HashMap<Uuid, ArrayView2<f32>>,
        outputs: &HashMap<Uuid, ArrayView2<f32>>,
        output_gradient: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>>;

    /// Steps any learned values against the gradient totals at the end of a batch of `n` rows.
    /// Does nothing by default.
    fn training_step(
        &mut self,
        _learning_rate: f32,
        _n: f32
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn clone_box(&self) -> Box<dyn ModelNode>;

    /// This node as an [`InputNode`] if it reads data sheet rows, `None` by default.
    fn as_input_node(&self) -> Option<&dyn InputNode> { None }

    /// This node as an [`OutputNode`] if it predicts data sheet columns, `None` by default.
    fn as_output_node(&self) -> Option<&dyn OutputNode> { None }
}

impl Clone for Box<dyn ModelNode> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}
