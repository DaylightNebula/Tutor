use std::hash::Hash;

use ahash::{HashSet, HashMap};
use anyhow::Context;
use derive_more::{Deref, DerefMut};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub mod design;
pub mod model;

/// A basic graph directional cyclic graph implementation to allow nodes
/// to pass information through graphs to produce some outputs.
///
/// Generic T: The data stored in each node, must implement a graph node type ID.
///     * Note: If graphs only have one possible type of node, they may all
///             return the same graph node type ID.
/// Generic I: How are input and output slots of nodes identified.
///
/// Saved as just its nodes, the type lookup is rebuilt from them when loaded.
#[derive(Default, Serialize, Deserialize, Clone)]
#[serde(from = "SavedGraph<T, I>", bound(
    serialize = "T: Serialize, I: Serialize",
    deserialize = "T: Deserialize<'de>, I: Deserialize<'de>"
))]
pub struct Graph<T: Clone + GraphNodeTypeId, I: Clone + Eq + Hash> {
    pub nodes: HashMap<Uuid, Node<T, I>>,
    #[serde(skip)]
    pub type_lookup: HashMap<Uuid, HashSet<Uuid>>
}

/// The saved form of a [`Graph`], its nodes without the type lookup worked out from them.
///
/// Fields:
/// * nodes: Every node of the graph, keyed by its ID.
#[derive(Deserialize)]
#[serde(bound(deserialize = "T: Deserialize<'de>, I: Deserialize<'de>"))]
struct SavedGraph<T: Clone + GraphNodeTypeId, I: Clone + Eq + Hash> {
    nodes: HashMap<Uuid, Node<T, I>>
}

impl<T: Clone + GraphNodeTypeId, I: Clone + Eq + Hash> From<SavedGraph<T, I>> for Graph<T, I> {
    fn from(saved: SavedGraph<T, I>) -> Self {
        let mut type_lookup: HashMap<Uuid, HashSet<Uuid>> = HashMap::default();
        for (id, node) in &saved.nodes {
            type_lookup
                .entry(node.data.get_type_id())
                .or_default()
                .insert(*id);
        }
        Self { nodes: saved.nodes, type_lookup }
    }
}

/// An internal node used for `GraphNode`.  Stores the nodes data (T), and
/// its outgoing links.
#[derive(Clone, Deref, DerefMut, Serialize, Deserialize)]
pub struct Node<T: Clone + GraphNodeTypeId, I: Clone + Eq + Hash> {
    #[deref] #[deref_mut]
    data: T,
    outgoing_links: HashMap<I, (Uuid, I)>
}

impl<T: Clone + GraphNodeTypeId, I: Clone + Eq + Hash> Node<T, I> {
    /// Every link out of this node, keyed by output slot, as the node and input slot it feeds.
    pub fn outgoing_links(&self) -> &HashMap<I, (Uuid, I)> { &self.outgoing_links }
}

/// Trait to identify a types graph type ID.  Must be the same between runs.
pub trait GraphNodeType {
    fn type_id() -> Uuid;
}

/// Trait to identify a types graph type ID for different nodes data.  Must
/// be the same between runs.
pub trait GraphNodeTypeId {
    fn get_type_id(&self) -> Uuid;
}

impl <T: Clone + GraphNodeTypeId, I: Clone + Eq + Hash> Graph<T, I> {
    /// Get the content of a node of type T immutably using its ID.
    pub fn get(&self, id: Uuid) -> Option<&T> {
        self.nodes.get(&id).map(|a| &a.data)
    }

    /// Get the content of a node of type T mutably using its ID.
    pub fn get_mut(&mut self, id: Uuid) -> Option<&mut T> {
        self.nodes.get_mut(&id).map(|a| &mut a.data)
    }

    /// Returns all nodes that are of the given type of G.
    pub fn all_of_type<G: GraphNodeType>(&self) -> impl Iterator<Item = &T> {
        self.type_lookup.get(&G::type_id())
            .into_iter()
            .flatten()
            .map(|id| &self.nodes[id].data)
    }

    /// Returns all nodes that are of the given type of G.
    pub fn all_of_type_mut<G: GraphNodeType>(&mut self) -> impl Iterator<Item = &mut T> {
        let ids = self.type_lookup.get(&G::type_id());
        self.nodes
            .iter_mut()
            .filter(move |(id, _)| ids.is_some_and(|set| set.contains(*id)))
            .map(|(_, node)| &mut node.data)
    }

    /// Insert a new node of type T into this graph.
    ///
    /// Returns the nodes assigned ID.
    pub fn insert(&mut self, node: T) -> Uuid {
        let id = Uuid::new_v4();
        self.insert_id(id, node);
        return id;
    }

    /// Insert a new node of type T at a specific id.
    pub fn insert_id(&mut self, id: Uuid, data: T) {
        let type_id = data.get_type_id();
        self.nodes.insert(id, Node { data, outgoing_links: HashMap::default() });
        self.type_lookup
            .entry(type_id)
            .or_default()
            .insert(id);
    }

    /// Remove a specific node of a given ID.
    ///
    /// Returns an option that is filled if the ID
    /// referenced a node.
    pub fn remove(&mut self, id: Uuid) -> Option<T> {
        let Some(removed) = self.nodes.remove(&id)
            else { return None };

        self.type_lookup
            .entry(removed.get_type_id())
            .or_default()
            .remove(&id);

        return Some(removed.data);
    }

    /// Establish a one directional link between one output slot of type I
    pub fn link(&mut self, from: Uuid, from_output_id: I, to: Uuid, to_input_id: I) -> anyhow::Result<()> {
        // filter some illegal states
        if from == to { anyhow::bail!("Nodes cannot reference themselves directly") }
        if !self.nodes.contains_key(&to) { anyhow::bail!("To ID does not reference an actual node in the graph") }

        // get from node
        let node = self.nodes.get_mut(&from)
            .context("From ID does not reference an actual node in the graph")?;

        // add link
        node.outgoing_links.insert(from_output_id, (to, to_input_id));

        Ok(())
    }
}

impl <T: GraphNodeTypeId + ?Sized> GraphNodeTypeId for Box<T> {
    fn get_type_id(&self) -> Uuid { (**self).get_type_id() }
}
