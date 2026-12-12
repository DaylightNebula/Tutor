use std::fmt::Debug;

use ahash::HashMap;
use derive_more::Constructor;
use getset::Getters;
use ndarray::{Array1, Array2, ArrayView2};
use uuid::{Uuid, uuid};

use crate::{data::{DataSheet, DataStorage}, graph::{GraphNodeTypeId, GraphNodeType}};

pub mod combine;
pub mod inputs;
pub mod mean_pool;
pub mod outputs;
pub mod registry;
pub mod splitter;
pub mod text_embedding;
pub mod weights;
pub mod zero_neg;

const BUILDER_ID: Uuid = uuid!("b40583bc-0e37-4b4e-b8c1-ad435577eede");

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
/// * choices: The only values the setting may take, shown as a list to pick from, or `None` if
///   any value of the default's kind is allowed.
#[derive(Debug, Clone, Getters)]
pub struct Parameter {
    #[getset(get = "pub")]
    display_name: String,
    #[getset(get = "pub")]
    default_data: DataStorage,
    #[getset(get = "pub")]
    choices: Option<Vec<String>>
}

impl Parameter {
    /// A setting shown as `display_name` that starts at `default_data`.
    pub fn new(display_name: String, default_data: DataStorage) -> Self {
        Self { display_name, default_data, choices: None }
    }

    /// Limits the setting to one of `choices`.
    pub fn with_choices(mut self, choices: Vec<String>) -> Self {
        self.choices = Some(choices);
        self
    }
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

/// A code style builder to turn some kind of builder type into a `ModelNode` instance.
#[typetag::serde(tag = "type")]
pub trait ModelNodeBuilder {

    /// Clone this object into a box of its clone.
    fn clone_box(&self) -> Box<dyn ModelNodeBuilder>;

    /// A list of this nodes inputs mapped to the outputs node ID and output ID that feeds it.
    ///
    /// Key: Input ID
    /// Value: (Parent Node ID, Output ID)
    fn inputs(&self) -> Vec<(Uuid, (Uuid, Uuid))>;

    /// Builds self into a model node.
    fn build(
        &self,
        sample_data: &DataSheet,
        input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Box<dyn ModelNode>>;
}

impl Clone for Box<dyn ModelNodeBuilder> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

impl GraphNodeTypeId for Box<dyn ModelNodeBuilder> {
    fn get_type_id(&self) -> Uuid {
        BUILDER_ID
    }
}

/// Lists a node type's settings and ports and creates nodes of it, used by
/// [`NodeType`](registry::NodeType) so a [`GraphDesigner`](crate::graph::designer::GraphDesigner)
/// can offer, check, and build the node type without knowing it.
pub trait ModelNodeDesign: GraphNodeType + ModelNode {
    /// Every setting the node type takes with `params` set, keyed by param ID.  Most node types
    /// ignore `params`, but some take more settings as others grow, such as one per output.
    fn available_params(params: &HashMap<Uuid, DataStorage>) -> HashMap<Uuid, Parameter>;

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

/// A node that starts the graph by reading data sheet rows, such as an input column.  Exposed
/// through [`ModelNode::as_input_node`](crate::nodes::ModelNode::as_input_node).
pub trait InputNode {

    /// What input column does this node take from our data set.
    fn input_name(&self) -> &str;

    /// Converts data sheet rows into this node's outputs, one row per data sheet row, keyed by
    /// output port.  Used in place of `forward` for every prediction and training pass.
    fn encode_inputs(&self, storage: &DataStorage) -> anyhow::Result<Array1<f32>>;
}

/// A node that ends the graph by predicting data sheet columns, such as an output column.  Exposed
/// through [`ModelNode::as_output_node`](crate::nodes::ModelNode::as_output_node).
pub trait OutputNode {
    /// The name of this output in its data set.
    fn output_name(&self) -> &str;

    /// Decode some floats to its storage equivalent.
    fn decode_storage(&self, target: ArrayView2<f32>) -> anyhow::Result<DataStorage>;

    /// Encode some storage back into floats, useful for the backward pass.
    fn encode_storage(&self, storage: DataStorage) -> anyhow::Result<Vec<f32>>;
}
