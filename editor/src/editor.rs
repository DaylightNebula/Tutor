use std::collections::{BTreeMap, HashMap};

use deltos_node_graphs::{editor::NodeGraphEditor, tiles::NodeGraphTile};
use gearbox::{anyhow::{self, Context}, glam::Vec2, ui::UiBundle};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tutor_core::{
    graph::designer::GraphDesigner,
    nodes::registry::{node_type, node_types}
};
use uuid::Uuid;

use crate::{overlay, tiles::{NodeTile, PortWire, Side, port_id}};

/// Key of the tile positions in a saved design.  `GraphDesigner` ignores keys it doesn't know,
/// so designs saved by the editor still load anywhere else.
pub const POSITIONS_KEY: &str = "editor_positions";

/// Key of the wires' anchors in a saved design, the points the wires are drawn bending through.
pub const ANCHORS_KEY: &str = "editor_anchors";

/// Where the first automatically placed tile goes, in logical pixels from the graph's top left.
const LAYOUT_ORIGIN: Vec2 = Vec2::new(40.0, 40.0);

/// Space between automatically placed columns of tiles, one column per depth in the graph.
const LAYOUT_COLUMN_SPACING: f32 = 280.0;

/// Space between automatically placed tiles in the same column.
const LAYOUT_ROW_SPACING: f32 = 220.0;

/// Tile positions keyed by node ID, as saved under `POSITIONS_KEY`.
type Positions = HashMap<Uuid, [f32; 2]>;

/// The anchors of one wire, as saved under `ANCHORS_KEY`.
///
/// Fields:
/// * from: ID of the node the wire leaves.
/// * output: Name of the output port the wire leaves.
/// * to: ID of the node the wire enters.
/// * input: Name of the input port the wire enters.
/// * anchors: The points the wire bends through, from the output to the input.
#[derive(Debug, Clone, PartialEq, PartialOrd, Serialize, Deserialize)]
struct SavedAnchors {
    from: Uuid,
    output: String,
    to: Uuid,
    input: String,
    anchors: Vec<[f32; 2]>
}

/// Node graph editor for graph design files (`.tutordesign`), the json written by
/// `GraphDesigner::serialize` plus the editor's tile positions and wire anchors.  Each node is a
/// tile, keyed by its node ID, and each wire is a connection from an output port to an input
/// port.  An input port fed by several wires joins them in the order they were connected.  Tiles
/// without a saved position are laid out by depth.  The columns a design reads and predicts come
/// from its column nodes, see `GraphDesigner::schema`.
///
/// Fields:
/// * tiles: A tile per node of the design, in the order the nodes were added.
#[derive(Debug, Default)]
pub struct ModelEditor {
    tiles: Vec<NodeTile>
}

/// Reads a saved design: the graph and its tile positions.  A design saved without positions
/// gets none.
///
/// # Errors
/// * `content` isn't a graph design, see `GraphDesigner::deserialize`.
/// * The positions are invalid.
pub fn read_design(content: &str) -> anyhow::Result<(GraphDesigner, Positions)> {
    let designer = GraphDesigner::deserialize(content).context("not a model design")?;
    let saved: Value = serde_json::from_str(content)?;
    let positions = match saved.get(POSITIONS_KEY) {
        Some(positions) => serde_json::from_value(positions.clone()).context("tile positions are invalid")?,
        None => Positions::new()
    };
    Ok((designer, positions))
}

/// Writes a design with its tile positions, to be read back by `read_design`.
///
/// # Errors
/// * The design can't be written as json.
pub fn write_design(designer: &GraphDesigner, positions: &Positions) -> anyhow::Result<String> {
    // write through a json value so keys always come out in the same order
    let mut saved: Value = serde_json::from_str(&designer.serialize()?)?;
    let fields = saved
        .as_object_mut()
        .context("design wasn't saved as an object")?;
    let positions = positions
        .iter()
        .collect::<BTreeMap<_, _>>();
    fields.insert(POSITIONS_KEY.into(), serde_json::to_value(positions)?);
    Ok(serde_json::to_string_pretty(&saved)?)
}

impl ModelEditor {
    /// The graph the tiles and their wires draw.  Wires into ports a tile no longer has, such as
    /// after a param changed its ports, are left out.
    ///
    /// # Errors
    /// * A tile's node type or params are refused by the designer.
    pub fn designer(&self) -> anyhow::Result<GraphDesigner> {
        let mut designer = GraphDesigner::new();
        for tile in &self.tiles {
            designer.insert_node(tile.tile_id(), tile.node_type().name)?;
            for (name, value) in tile.params() {
                designer.set_param(tile.tile_id(), name, value.clone())?;
            }
        }

        // connect every wire in the order it was made, so ports join their sources in that order
        let mut wires = self.tiles
            .iter()
            .flat_map(|tile| tile
                .wires()
                .iter()
                .map(move |wire| (tile.tile_id(), wire)))
            .collect::<Vec<(Uuid, &PortWire)>>();
        wires.sort_by_key(|(_, wire)| wire.order);
        for (from, wire) in wires {
            let to = wire.wire.target_tile();
            let Some(to_port) = self
                .tile(to)
                .and_then(|tile| tile.port_name(Side::Input, wire.wire.target_input())) else { continue };
            designer.connect(from, wire.output, to, to_port)?;
        }
        Ok(designer)
    }

    /// The tile with `id`, if there is one.
    fn tile(&self, id: Uuid) -> Option<&NodeTile> {
        self.tiles
            .iter()
            .find(|tile| tile.tile_id() == id)
    }
}

impl NodeGraphEditor for ModelEditor {
    type Tile = NodeTile;

    fn name(&self) -> String { "Model Design".into() }

    fn file_types(&self) -> Vec<String> { vec!["tutordesign".into()] }

    fn open(content: &str) -> anyhow::Result<Self> {
        if content.trim().is_empty() { return Ok(Self::default()) }
        let (designer, positions) = read_design(content)?;

        // a tile per node in the order they were added, placed where saved or laid out by depth
        let mut nodes = designer
            .nodes()
            .iter()
            .collect::<Vec<_>>();
        nodes.sort_by_key(|(_, node)| node.rank());
        let layout = auto_layout(&designer, &nodes);
        let mut tiles = Vec::with_capacity(nodes.len());
        for (id, node) in &nodes {
            let position = positions
                .get(id)
                .map(|[x, y]| Vec2::new(*x, *y))
                .or_else(|| layout.get(id).copied())
                .unwrap_or(LAYOUT_ORIGIN);
            let params = node
                .params()
                .iter()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect();
            tiles.push(NodeTile::new(**id, node_type(node.node_type())?, params, position)?);
        }

        // wire every input port's sources in their join order
        let mut editor = Self { tiles };
        for (id, node) in &nodes {
            let mut ports = node
                .inputs()
                .iter()
                .collect::<Vec<_>>();
            ports.sort_by_key(|(port, _)| port.as_str());
            for (port, sources) in ports {
                for source in sources {
                    editor.tiles
                        .iter_mut()
                        .find(|tile| tile.tile_id() == source.node)
                        .with_context(|| format!("{} reads from missing node {}", designer.describe(**id), source.node))?
                        .connect(port_id(Side::Output, &source.port), **id, port_id(Side::Input, port))
                        .with_context(|| format!("cannot connect {} to {}", designer.describe(source.node), designer.describe(**id)))?;
                }
            }
        }

        // bend the wires through their saved anchors, skipping anchors of wires that are gone
        let saved: Value = serde_json::from_str(content)?;
        let anchors: Vec<SavedAnchors> = match saved.get(ANCHORS_KEY) {
            Some(anchors) => serde_json::from_value(anchors.clone()).context("wire anchors are invalid")?,
            None => Vec::new()
        };
        for wire in anchors {
            let Some(tile) = editor.tiles
                .iter_mut()
                .find(|tile| tile.tile_id() == wire.from) else { continue };
            let points = wire.anchors
                .iter()
                .map(|[x, y]| Vec2::new(*x, *y))
                .collect();
            let _ = tile.set_anchors(port_id(Side::Output, &wire.output), wire.to, port_id(Side::Input, &wire.input), points);
        }
        Ok(editor)
    }

    fn save(&self) -> anyhow::Result<String> {
        let positions = self.tiles
            .iter()
            .map(|tile| (tile.tile_id(), [tile.position().x, tile.position().y]))
            .collect();
        let design = write_design(&self.designer()?, &positions)?;

        // add every anchored wire that is still in the design, sorted so saves always match
        let mut anchors = Vec::new();
        for tile in &self.tiles {
            for wire in tile.wires() {
                if wire.wire.anchors().is_empty() { continue }
                let to = wire.wire.target_tile();
                let Some(input) = self
                    .tile(to)
                    .and_then(|target| target.port_name(Side::Input, wire.wire.target_input())) else { continue };
                anchors.push(SavedAnchors {
                    from: tile.tile_id(),
                    output: wire.output.to_string(),
                    to,
                    input: input.to_string(),
                    anchors: wire.wire
                        .anchors()
                        .iter()
                        .map(|anchor| [anchor.x, anchor.y])
                        .collect()
                });
            }
        }
        if anchors.is_empty() { return Ok(design) }
        anchors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut saved: Value = serde_json::from_str(&design)?;
        saved
            .as_object_mut()
            .context("design wasn't saved as an object")?
            .insert(ANCHORS_KEY.into(), serde_json::to_value(anchors)?);
        Ok(serde_json::to_string_pretty(&saved)?)
    }

    fn new_tile_options(&self) -> Vec<String> {
        node_types()
            .iter()
            .map(|node_type| node_type.display_name.to_string())
            .collect()
    }

    fn new_tile(&mut self, name: String, position: Vec2) {
        let Some(node_type) = node_types()
            .into_iter()
            .find(|node_type| node_type.display_name == name) else { return };
        match NodeTile::new(Uuid::new_v4(), node_type, BTreeMap::new(), position) {
            Ok(tile) => self.tiles.push(tile),
            Err(err) => eprintln!("Failed to add a {name} tile: {err:#}")
        }
    }

    fn remove_tile(&mut self, tile_id: Uuid) -> anyhow::Result<()> {
        let index = self.tiles
            .iter()
            .position(|tile| tile.tile_id() == tile_id)
            .with_context(|| format!("No tile {tile_id} in the graph"))?;
        self.tiles.remove(index);
        Ok(())
    }

    fn tiles(&self) -> &[NodeTile] { &self.tiles }

    fn tiles_mut(&mut self) -> &mut [NodeTile] { &mut self.tiles }

    fn overlay(&self) -> Option<UiBundle> { overlay::overlay() }
}

/// Places every node in a column by its depth, the longest chain of nodes feeding it, so data
/// flows left to right.  Nodes in a column are stacked in the order given.  Nodes on a cycle or
/// reading from missing nodes are placed as if those inputs weren't there.
fn auto_layout(designer: &GraphDesigner, nodes: &[(&Uuid, &tutor_core::graph::designer::DesignNode)]) -> HashMap<Uuid, Vec2> {
    let inputs: HashMap<Uuid, Vec<Uuid>> = nodes
        .iter()
        .map(|(id, node)| {
            let sources = node
                .inputs()
                .values()
                .flatten()
                .map(|source| source.node)
                .filter(|source| designer.nodes().contains_key(source))
                .collect();
            (**id, sources)
        })
        .collect();

    // work out each node's depth, walking its inputs first
    let mut depths: HashMap<Uuid, usize> = HashMap::new();
    for (id, _) in nodes {
        depth_of(**id, &inputs, &mut depths, &mut Vec::new());
    }

    // stack each depth's nodes in a column
    let mut rows: HashMap<usize, usize> = HashMap::new();
    nodes
        .iter()
        .map(|(id, _)| {
            let depth = depths
                .get(*id)
                .copied()
                .unwrap_or(0);
            let row = rows
                .entry(depth)
                .or_default();
            let position = LAYOUT_ORIGIN + Vec2::new(depth as f32 * LAYOUT_COLUMN_SPACING, *row as f32 * LAYOUT_ROW_SPACING);
            *row += 1;
            (**id, position)
        })
        .collect()
}

/// The depth of `id`, remembered in `depths`.  `visiting` holds the nodes being walked, so an
/// input on a cycle back to one of them counts as depth 0 instead of recursing forever.
fn depth_of(id: Uuid, inputs: &HashMap<Uuid, Vec<Uuid>>, depths: &mut HashMap<Uuid, usize>, visiting: &mut Vec<Uuid>) -> usize {
    if let Some(depth) = depths.get(&id) { return *depth }
    let Some(node_inputs) = inputs.get(&id) else { return 0 };
    if visiting.contains(&id) { return 0 }

    visiting.push(id);
    let depth = node_inputs
        .iter()
        .map(|input| depth_of(*input, inputs, depths, visiting) + 1)
        .max()
        .unwrap_or(0);
    visiting.pop();
    depths.insert(id, depth);
    depth
}

#[cfg(test)]
mod tests {
    use super::*;

    use tutor_core::{
        data::{DataStorage, DataType, DesignSchema, SchemaEntry},
        graph::designer::DesignPort,
        nodes::{INPUT_PORT, OUTPUT_PORT, input_column::{COLUMN_PARAM, DATA_TYPE_PARAM}}
    };

    use crate::tiles::{INPUT_NODE, OUTPUT_NODE};

    /// A design where two input columns feed a weights node in the order `[second, first]`,
    /// followed by an activation and an output column.  Gives the design and the node IDs in the
    /// order first, second, weights, activation, output.
    fn design() -> anyhow::Result<(GraphDesigner, [Uuid; 5])> {
        let mut designer = GraphDesigner::new();
        let first = designer.add_node(INPUT_NODE)?;
        let second = designer.add_node(INPUT_NODE)?;
        let weights = designer.add_node("Weights")?;
        let activation = designer.add_node("ZeroNegative")?;
        let output = designer.add_node(OUTPUT_NODE)?;
        designer.set_param(first, COLUMN_PARAM, DataStorage::Enum("x".into()))?;
        designer.set_param(second, COLUMN_PARAM, DataStorage::Enum("y".into()))?;
        designer.set_param(weights, "depth", DataStorage::Integer(2))?;
        designer.set_param(output, COLUMN_PARAM, DataStorage::Enum("label".into()))?;
        designer.set_param(output, DATA_TYPE_PARAM, DataStorage::Enum("Enum".into()))?;
        designer.connect(second, OUTPUT_PORT, weights, INPUT_PORT)?;
        designer.connect(first, OUTPUT_PORT, weights, INPUT_PORT)?;
        designer.connect(weights, OUTPUT_PORT, activation, INPUT_PORT)?;
        designer.connect(activation, OUTPUT_PORT, output, INPUT_PORT)?;
        Ok((designer, [first, second, weights, activation, output]))
    }

    /// The design's json as the editor saves it, with no positions.
    fn saved_design() -> anyhow::Result<(String, [Uuid; 5])> {
        let (designer, ids) = design()?;
        Ok((write_design(&designer, &Positions::new())?, ids))
    }

    /// The tile with `id` in `editor`.
    fn tile(editor: &ModelEditor, id: Uuid) -> anyhow::Result<&NodeTile> {
        editor
            .tile(id)
            .with_context(|| format!("no tile {id}"))
    }

    /// The sources feeding the input port of node `id` in `designer`.
    fn sources(designer: &GraphDesigner, id: Uuid) -> Vec<Uuid> {
        designer
            .nodes()
            .get(&id)
            .and_then(|node| node.inputs().get(INPUT_PORT))
            .map(|sources| sources
                .iter()
                .map(|source: &DesignPort| source.node)
                .collect())
            .unwrap_or_default()
    }

    #[test]
    fn empty_files_open_as_empty_designs() -> anyhow::Result<()> {
        assert!(ModelEditor::open("")?.tiles().is_empty());
        assert!(ModelEditor::open("  \n")?.tiles().is_empty());
        Ok(())
    }

    #[test]
    fn files_that_arent_designs_fail_to_open() {
        assert!(ModelEditor::open("not json").is_err());
        assert!(ModelEditor::open(r#"{"nodes": {"x": 1}}"#).is_err());
    }

    #[test]
    fn old_layer_designs_fail_to_open_clearly() {
        let error = ModelEditor::open(r#"{"nodes": {}, "schema": {"inputs": [], "outputs": []}}"#).expect_err("layer design opened");

        assert!(format!("{error:#}").contains("old layer based"), "{error:#}");
    }

    #[test]
    fn saving_keeps_every_node_and_the_join_order_of_its_sources() -> anyhow::Result<()> {
        let (saved, [first, second, weights, activation, output]) = saved_design()?;

        let editor = ModelEditor::open(&saved)?;
        let (designer, _) = read_design(&editor.save()?)?;

        assert_eq!(designer.nodes().len(), 5);
        assert!(sources(&designer, first).is_empty());
        assert_eq!(sources(&designer, weights), vec![second, first]);
        assert_eq!(sources(&designer, activation), vec![weights]);
        assert_eq!(sources(&designer, output), vec![activation]);
        Ok(())
    }

    #[test]
    fn saved_designs_still_build_into_models() -> anyhow::Result<()> {
        let (saved, ids) = saved_design()?;
        let entry = |name: &str, data_type| SchemaEntry { name: name.into(), data_type };
        let schema = DesignSchema {
            inputs: vec![entry("x", DataType::Decimal), entry("y", DataType::Decimal)],
            outputs: vec![entry("label", DataType::Enum)]
        };
        let sheet = tutor_core::data::DataSheet::from_csv(schema.to_schema(), "x,y,label\n1,2,a\n3,4,b\n")?;

        let editor = ModelEditor::open(&saved)?;
        let model = read_design(&editor.save()?)?.0.build(&sheet)?;
        assert_eq!(read_design(&editor.save()?)?.0.schema()?, schema);

        assert_eq!(model.order().len(), ids.len());
        Ok(())
    }

    #[test]
    fn positions_are_saved_and_reopened() -> anyhow::Result<()> {
        let (saved, [_, _, weights, _, _]) = saved_design()?;
        let mut editor = ModelEditor::open(&saved)?;
        editor
            .tiles_mut()
            .iter_mut()
            .find(|tile| tile.tile_id() == weights)
            .context("no weights tile")?
            .set_position(Vec2::new(12.5, 600.0));

        let reopened = ModelEditor::open(&editor.save()?)?;

        assert_eq!(tile(&reopened, weights)?.position(), Vec2::new(12.5, 600.0));
        Ok(())
    }

    #[test]
    fn tiles_dropped_in_the_graph_save_their_new_position() -> anyhow::Result<()> {
        use deltos_node_graphs::SharedGraph;

        let (saved, [_, _, weights, _, _]) = saved_design()?;
        let graph = std::sync::Mutex::new(ModelEditor::open(&saved)?);

        graph.set_tile_position(weights, Vec2::new(321.0, 654.0));

        let (_, positions) = read_design(&SharedGraph::save(&graph)?)?;
        assert_eq!(positions.get(&weights), Some(&[321.0, 654.0]));
        Ok(())
    }

    #[test]
    fn unsaved_positions_are_laid_out_by_depth() -> anyhow::Result<()> {
        let (saved, [first, second, weights, activation, output]) = saved_design()?;
        let mut value: Value = serde_json::from_str(&saved)?;
        value
            .as_object_mut()
            .context("design wasn't saved as an object")?
            .remove(POSITIONS_KEY);

        let editor = ModelEditor::open(&value.to_string())?;

        let x = |id: Uuid| tile(&editor, id).map(|tile| tile.position().x);
        assert_eq!(x(first)?, x(second)?);
        assert_ne!(tile(&editor, first)?.position().y, tile(&editor, second)?.position().y);
        assert!(x(first)? < x(weights)?);
        assert!(x(weights)? < x(activation)?);
        assert!(x(activation)? < x(output)?);
        Ok(())
    }

    #[test]
    fn saving_twice_gives_the_same_text() -> anyhow::Result<()> {
        let (saved, _) = saved_design()?;
        let editor = ModelEditor::open(&saved)?;

        assert_eq!(editor.save()?, editor.save()?);
        assert_eq!(ModelEditor::open(&editor.save()?)?.save()?, editor.save()?);
        Ok(())
    }

    #[test]
    fn every_node_type_can_be_added_by_display_name() -> anyhow::Result<()> {
        let mut editor = ModelEditor::default();

        for name in editor.new_tile_options() {
            editor.new_tile(name, Vec2::ZERO);
        }

        let titles = editor
            .tiles()
            .iter()
            .map(NodeGraphTile::title)
            .collect::<Vec<_>>();
        assert_eq!(titles, ["Input Column", "Output Column", "Weights", "Zero Negative (ReLU)"]);
        assert_eq!(read_design(&editor.save()?)?.0.nodes().len(), 4);
        Ok(())
    }

    #[test]
    fn wire_anchors_are_saved_and_reopened() -> anyhow::Result<()> {
        let (saved, [first, _, weights, _, _]) = saved_design()?;
        let mut editor = ModelEditor::open(&saved)?;
        let anchors = vec![Vec2::new(10.0, 20.0), Vec2::new(-5.5, 300.0)];
        editor.tiles
            .iter_mut()
            .find(|tile| tile.tile_id() == first)
            .context("no first tile")?
            .set_anchors(port_id(Side::Output, OUTPUT_PORT), weights, port_id(Side::Input, INPUT_PORT), anchors.clone())?;

        let reopened = ModelEditor::open(&editor.save()?)?;

        let wire = &tile(&reopened, first)?.wires()[0];
        assert_eq!(wire.wire.anchors(), &anchors);
        assert_eq!(reopened.save()?, editor.save()?);
        Ok(())
    }

    #[test]
    fn the_iris_graphs_designs_open_and_save_unchanged() -> anyhow::Result<()> {
        let designs = format!("{}/designs", env!("CARGO_MANIFEST_DIR"));
        let mut opened = 0;
        for entry in std::fs::read_dir(&designs).with_context(|| format!("can't list {designs}"))? {
            let path = entry?.path();
            let text = std::fs::read_to_string(&path)?;

            let editor = ModelEditor::open(&text).with_context(|| format!("can't open {}", path.display()))?;
            let (saved, _) = read_design(&editor.save()?)?;

            // the editor adds positions but keeps the graph as it was
            let (original, _) = read_design(&text)?;
            assert_eq!(saved.serialize()?, original.serialize()?, "{}", path.display());
            assert!(!saved.schema()?.inputs.is_empty(), "{} has no input columns", path.display());
            opened += 1;
        }
        assert_eq!(opened, 4);
        Ok(())
    }

    #[test]
    fn the_schema_comes_from_the_column_nodes() -> anyhow::Result<()> {
        let (saved, _) = saved_design()?;
        let entry = |name: &str, data_type| SchemaEntry { name: name.into(), data_type };

        let editor = ModelEditor::open(&saved)?;

        assert_eq!(editor.designer()?.schema()?, DesignSchema {
            inputs: vec![entry("x", DataType::Decimal), entry("y", DataType::Decimal)],
            outputs: vec![entry("label", DataType::Enum)]
        });
        Ok(())
    }

    #[test]
    fn schemas_saved_by_older_editors_are_dropped() -> anyhow::Result<()> {
        let (saved, _) = saved_design()?;
        let mut value: Value = serde_json::from_str(&saved)?;
        value
            .as_object_mut()
            .context("design wasn't saved as an object")?
            .insert("schema".into(), serde_json::json!({ "inputs": [], "outputs": [] }));

        let editor = ModelEditor::open(&value.to_string())?;

        assert!(!editor.save()?.contains("\"schema\""));
        Ok(())
    }

    #[test]
    fn the_overlay_is_drawn_natively() {
        assert!(ModelEditor::default().overlay().is_some());
    }

    #[test]
    fn removed_tiles_are_left_out_of_the_design() -> anyhow::Result<()> {
        let (saved, [_, second, weights, _, _]) = saved_design()?;
        let mut editor = ModelEditor::open(&saved)?;

        // the node graph disconnects wires into a tile before removing it, wires out of it go with it
        editor.remove_tile(second)?;

        let (designer, _) = read_design(&editor.save()?)?;
        assert!(!designer.nodes().contains_key(&second));
        assert_eq!(sources(&designer, weights).len(), 1);
        assert!(editor.remove_tile(second).is_err());
        Ok(())
    }
}
