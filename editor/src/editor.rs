use std::collections::{BTreeMap, HashMap};

use deltos_node_graphs::{editor::NodeGraphEditor, tiles::NodeGraphTile};
use gearbox::{anyhow::{self, Context}, glam::Vec2, ui::UiBundle};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tutor_core::{
    data::{DataType, DesignSchema, SchemaEntry},
    graph::{GraphNodeType, design::{DesignGraph, DesignNode}},
    nodes::{
        input_cell::{self, DATA_TYPES, InputColumnNode}, output_cell::{self, OutputColumnNode},
        registry::NodeType
    }
};
use uuid::Uuid;

use crate::{overlay, tiles::{NodeTile, Side, port_id}};

/// Key of the tile positions in a saved design.  `DesignGraph` ignores keys it doesn't know,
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
/// * output: ID of the output port the wire leaves.
/// * to: ID of the node the wire enters.
/// * input: ID of the input port the wire enters.
/// * anchors: The points the wire bends through, from the output to the input.
#[derive(Debug, Clone, PartialEq, PartialOrd, Serialize, Deserialize)]
struct SavedAnchors {
    from: Uuid,
    output: Uuid,
    to: Uuid,
    input: Uuid,
    anchors: Vec<[f32; 2]>
}

/// Node graph editor for graph design files (`.tutordesign`), a serialized `DesignGraph` plus the
/// editor's tile positions and wire anchors.  Each node is a tile, keyed by its node ID, and each
/// wire is a link from an output port to an input port.  Every port takes one wire, outputs are
/// joined with a Combine node and cut apart with a Splitter node.  Tiles without a saved position
/// are laid out by depth.  The columns a design reads and predicts come from its column nodes,
/// see `design_schema`.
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
/// * `content` isn't a graph design, or is a design from an older version of tutor.
/// * The positions are invalid.
pub fn read_design(content: &str) -> anyhow::Result<(DesignGraph, Positions)> {
    let saved: Value = serde_json::from_str(content).context("not a model design")?;
    if saved.get("schema").is_some() {
        anyhow::bail!("this is an old layer based design, which can no longer be opened");
    }
    if saved.get("format").and_then(Value::as_str) == Some("tutor-graph-designer") {
        anyhow::bail!("this is an old graph design with named ports, which can no longer be opened");
    }
    let design: DesignGraph = serde_json::from_value(saved.clone()).context("not a model design")?;
    let positions = match saved.get(POSITIONS_KEY) {
        Some(positions) => serde_json::from_value(positions.clone()).context("tile positions are invalid")?,
        None => Positions::new()
    };
    Ok((design, positions))
}

/// Writes a design with its tile positions, to be read back by `read_design`.
///
/// # Errors
/// * The design can't be written as json.
pub fn write_design(design: &DesignGraph, positions: &Positions) -> anyhow::Result<String> {
    // write through a json value so keys always come out in the same order
    let mut saved = serde_json::to_value(design)?;
    let fields = saved
        .as_object_mut()
        .context("design wasn't saved as an object")?;
    let positions = positions
        .iter()
        .collect::<BTreeMap<_, _>>();
    fields.insert(POSITIONS_KEY.into(), serde_json::to_value(positions)?);
    Ok(serde_json::to_string_pretty(&saved)?)
}

/// The columns `design` reads and predicts, from its input and output column nodes, each list
/// sorted by column name.
///
/// # Errors
/// * A column node has a blank column or an unknown data type.
/// * A column is read or predicted twice, or both read and predicted.
pub fn design_schema(design: &DesignGraph) -> anyhow::Result<DesignSchema> {
    let mut schema = DesignSchema::default();
    let mut seen: HashMap<String, DataType> = HashMap::new();
    for node in design.nodes.values() {
        let (column_param, data_type_param, entries) = match node.id() {
            id if id == InputColumnNode::type_id() => (input_cell::COLUMN_PARAM, input_cell::DATA_TYPE_PARAM, &mut schema.inputs),
            id if id == OutputColumnNode::type_id() => (output_cell::COLUMN_PARAM, output_cell::DATA_TYPE_PARAM, &mut schema.outputs),
            _ => continue
        };
        let column = match node.params().get(&column_param) {
            Some(tutor_core::data::DataStorage::Enum(column)) if !column.trim().is_empty() => column.clone(),
            _ => anyhow::bail!("a column node has no column set")
        };
        let data_type = match node.params().get(&data_type_param) {
            Some(tutor_core::data::DataStorage::Enum(name)) => DATA_TYPES
                .iter()
                .find(|(_, known)| known == name)
                .map(|(data_type, _)| *data_type)
                .with_context(|| format!("column {column} has unknown data type {name}"))?,
            _ => anyhow::bail!("column {column} has no data type set")
        };
        anyhow::ensure!(seen.insert(column.clone(), data_type).is_none(), "column {column} is used by more than one column node");
        entries.push(SchemaEntry { name: column, data_type });
    }
    schema.inputs.sort_by(|a, b| a.name.cmp(&b.name));
    schema.outputs.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(schema)
}

impl ModelEditor {
    /// The design the tiles and their wires draw.  Wires into ports a tile no longer has, such as
    /// after a param changed its ports, are left out.
    ///
    /// # Errors
    /// * A tile's node type or params are refused by the design.
    pub fn design(&self) -> anyhow::Result<DesignGraph> {
        let mut design = DesignGraph::new();
        for tile in &self.tiles {
            let mut node = DesignNode::from_type_id(tile.node_type().id)?;
            node.set_params(tile
                .params()
                .iter()
                .map(|(param, value)| (*param, value.clone()))
                .collect())
                .with_context(|| format!("{} has invalid params", tile.title()))?;
            design.insert_id(tile.tile_id(), node);
        }

        // link every wire into a port its target still has
        for tile in &self.tiles {
            for wire in tile.wires() {
                let to = wire.wire.target_tile();
                let Some(to_port) = self
                    .tile(to)
                    .and_then(|target| target.port(Side::Input, wire.wire.target_input())) else { continue };
                design.link(tile.tile_id(), wire.output, to, to_port)?;
            }
        }
        Ok(design)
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
        let (design, positions) = read_design(content)?;

        // a tile per node, ordered and placed by depth unless a position was saved
        let layout = auto_layout(&design);
        let mut nodes = design
            .nodes
            .iter()
            .collect::<Vec<_>>();
        nodes.sort_by(|(a, _), (b, _)| {
            let place = |id: &Uuid| layout
                .get(id)
                .map(|position| (position.x, position.y))
                .unwrap_or_default();
            place(a)
                .partial_cmp(&place(b))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(b))
        });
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
                .map(|(param, value)| (*param, value.clone()))
                .collect();
            tiles.push(NodeTile::new(**id, NodeType::find(node.id())?, params, position)?);
        }

        // wire every link
        let mut editor = Self { tiles };
        for (id, node) in &nodes {
            for (output, (to, input)) in node.outgoing_links() {
                editor.tiles
                    .iter_mut()
                    .find(|tile| tile.tile_id() == **id)
                    .with_context(|| format!("missing node {id}"))?
                    .connect(port_id(Side::Output, *output), *to, port_id(Side::Input, *input))
                    .with_context(|| format!("cannot connect node {id} to node {to}"))?;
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
            let _ = tile.set_anchors(port_id(Side::Output, wire.output), wire.to, port_id(Side::Input, wire.input), points);
        }
        Ok(editor)
    }

    fn save(&self) -> anyhow::Result<String> {
        let positions = self.tiles
            .iter()
            .map(|tile| (tile.tile_id(), [tile.position().x, tile.position().y]))
            .collect();
        let design = write_design(&self.design()?, &positions)?;

        // add every anchored wire that is still in the design, sorted so saves always match
        let mut anchors = Vec::new();
        for tile in &self.tiles {
            for wire in tile.wires() {
                if wire.wire.anchors().is_empty() { continue }
                let to = wire.wire.target_tile();
                let Some(input) = self
                    .tile(to)
                    .and_then(|target| target.port(Side::Input, wire.wire.target_input())) else { continue };
                anchors.push(SavedAnchors {
                    from: tile.tile_id(),
                    output: wire.output,
                    to,
                    input,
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
        NodeType::all()
            .iter()
            .map(|node_type| node_type.display_name.to_string())
            .collect()
    }

    fn new_tile(&mut self, name: String, position: Vec2) {
        let Some(node_type) = NodeType::all()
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
/// flows left to right.  Nodes in a column are stacked in ID order.  Nodes on a cycle or reading
/// from missing nodes are placed as if those inputs weren't there.
fn auto_layout(design: &DesignGraph) -> HashMap<Uuid, Vec2> {
    let mut inputs: HashMap<Uuid, Vec<Uuid>> = design
        .nodes
        .keys()
        .map(|id| (*id, Vec::new()))
        .collect();
    for (from, node) in &design.nodes {
        for (to, _) in node.outgoing_links().values() {
            if let Some(sources) = inputs.get_mut(to) {
                sources.push(*from);
            }
        }
    }

    // work out each node's depth, walking its inputs first
    let mut ids = design
        .nodes
        .keys()
        .copied()
        .collect::<Vec<_>>();
    ids.sort();
    let mut depths: HashMap<Uuid, usize> = HashMap::new();
    for id in &ids {
        depth_of(*id, &inputs, &mut depths, &mut Vec::new());
    }

    // stack each depth's nodes in a column
    let mut rows: HashMap<usize, usize> = HashMap::new();
    ids
        .iter()
        .map(|id| {
            let depth = depths
                .get(id)
                .copied()
                .unwrap_or(0);
            let row = rows
                .entry(depth)
                .or_default();
            let position = LAYOUT_ORIGIN + Vec2::new(depth as f32 * LAYOUT_COLUMN_SPACING, *row as f32 * LAYOUT_ROW_SPACING);
            *row += 1;
            (*id, position)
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
        data::{DataSheet, DataStorage},
        graph::model::ModelGraph,
        nodes::{combine::{self, CombineNode}, weights::{self, WeightsNode}, zero_neg::{self, ZeroNegativeNode}}
    };

    /// Adds a node of type `type_id` with the given params to `design`, giving its ID.
    fn add(design: &mut DesignGraph, type_id: Uuid, params: &[(Uuid, DataStorage)]) -> anyhow::Result<Uuid> {
        let mut node = DesignNode::from_type_id(type_id)?;
        node.set_params(params
            .iter()
            .cloned()
            .collect())?;
        Ok(design.insert(node))
    }

    /// A design where two input columns are joined by a combine node in the order `[first,
    /// second]`, followed by weights, an activation, and an output column.  Gives the design and
    /// the node IDs in the order first, second, combine, weights, activation, output.
    fn design() -> anyhow::Result<(DesignGraph, [Uuid; 6])> {
        let mut design = DesignGraph::new();
        let first = add(&mut design, InputColumnNode::type_id(), &[(input_cell::COLUMN_PARAM, DataStorage::Enum("x".into()))])?;
        let second = add(&mut design, InputColumnNode::type_id(), &[(input_cell::COLUMN_PARAM, DataStorage::Enum("y".into()))])?;
        let combine = add(&mut design, CombineNode::type_id(), &[(combine::COUNT_PARAM, DataStorage::Integer(2))])?;
        let weights = add(&mut design, WeightsNode::type_id(), &[(weights::DEPTH_PARAM, DataStorage::Integer(2))])?;
        let activation = add(&mut design, ZeroNegativeNode::type_id(), &[])?;
        let output = add(&mut design, OutputColumnNode::type_id(), &[
            (output_cell::COLUMN_PARAM, DataStorage::Enum("label".into())),
            (output_cell::DATA_TYPE_PARAM, DataStorage::Enum("Enum".into()))
        ])?;
        design.link(first, input_cell::OUTPUT, combine, combine::input_port(0))?;
        design.link(second, input_cell::OUTPUT, combine, combine::input_port(1))?;
        design.link(combine, combine::OUTPUT, weights, weights::INPUT)?;
        design.link(weights, weights::OUTPUT, activation, zero_neg::INPUT)?;
        design.link(activation, zero_neg::OUTPUT, output, output_cell::INPUT)?;
        Ok((design, [first, second, combine, weights, activation, output]))
    }

    /// The design's json as the editor saves it, with no positions.
    fn saved_design() -> anyhow::Result<(String, [Uuid; 6])> {
        let (design, ids) = design()?;
        Ok((write_design(&design, &Positions::new())?, ids))
    }

    /// The tile with `id` in `editor`.
    fn tile(editor: &ModelEditor, id: Uuid) -> anyhow::Result<&NodeTile> {
        editor
            .tile(id)
            .with_context(|| format!("no tile {id}"))
    }

    /// Every link into node `id` of `design`, as the node it comes from and the input it enters.
    fn sources(design: &DesignGraph, id: Uuid) -> Vec<(Uuid, Uuid)> {
        let mut sources = design
            .nodes
            .iter()
            .flat_map(|(from, node)| node
                .outgoing_links()
                .values()
                .filter(|(to, _)| *to == id)
                .map(|(_, input)| (*from, *input)))
            .collect::<Vec<_>>();
        sources.sort();
        sources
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
    fn old_named_port_designs_fail_to_open_clearly() {
        let error = ModelEditor::open(r#"{"format": "tutor-graph-designer", "next_rank": 0, "nodes": {}}"#).expect_err("old design opened");

        assert!(format!("{error:#}").contains("named ports"), "{error:#}");
    }

    #[test]
    fn saving_keeps_every_node_and_link() -> anyhow::Result<()> {
        let (saved, [first, second, combine, weights, activation, output]) = saved_design()?;

        let editor = ModelEditor::open(&saved)?;
        let (design, _) = read_design(&editor.save()?)?;

        assert_eq!(design.nodes.len(), 6);
        assert!(sources(&design, first).is_empty());
        let mut expected = vec![(first, combine::input_port(0)), (second, combine::input_port(1))];
        expected.sort();
        assert_eq!(sources(&design, combine), expected);
        assert_eq!(sources(&design, weights), vec![(combine, weights::INPUT)]);
        assert_eq!(sources(&design, activation), vec![(weights, zero_neg::INPUT)]);
        assert_eq!(sources(&design, output), vec![(activation, output_cell::INPUT)]);
        Ok(())
    }

    #[test]
    fn saved_designs_convert_into_models() -> anyhow::Result<()> {
        let (saved, ids) = saved_design()?;
        let entry = |name: &str, data_type| SchemaEntry { name: name.into(), data_type };
        let schema = DesignSchema {
            inputs: vec![entry("x", DataType::Decimal), entry("y", DataType::Decimal)],
            outputs: vec![entry("label", DataType::Enum)]
        };
        let sheet = DataSheet::from_csv(schema.to_schema(), "x,y,label\n1,2,a\n3,4,b\n")?;

        let editor = ModelEditor::open(&saved)?;
        let (design, _) = read_design(&editor.save()?)?;
        let model = ModelGraph::from_design_graph(&design, &sheet)?;

        assert_eq!(design_schema(&design)?, schema);
        assert_eq!(model.nodes.len(), ids.len());
        Ok(())
    }

    #[test]
    fn positions_are_saved_and_reopened() -> anyhow::Result<()> {
        let (saved, [_, _, _, weights, _, _]) = saved_design()?;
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

        let (saved, [_, _, _, weights, _, _]) = saved_design()?;
        let graph = std::sync::Mutex::new(ModelEditor::open(&saved)?);

        graph.set_tile_position(weights, Vec2::new(321.0, 654.0));

        let (_, positions) = read_design(&SharedGraph::save(&graph)?)?;
        assert_eq!(positions.get(&weights), Some(&[321.0, 654.0]));
        Ok(())
    }

    #[test]
    fn unsaved_positions_are_laid_out_by_depth() -> anyhow::Result<()> {
        let (saved, [first, second, combine, weights, activation, output]) = saved_design()?;
        let mut value: Value = serde_json::from_str(&saved)?;
        value
            .as_object_mut()
            .context("design wasn't saved as an object")?
            .remove(POSITIONS_KEY);

        let editor = ModelEditor::open(&value.to_string())?;

        let x = |id: Uuid| tile(&editor, id).map(|tile| tile.position().x);
        assert_eq!(x(first)?, x(second)?);
        assert_ne!(tile(&editor, first)?.position().y, tile(&editor, second)?.position().y);
        assert!(x(first)? < x(combine)?);
        assert!(x(combine)? < x(weights)?);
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
        assert_eq!(titles, ["Combine", "Input Cell", "Output Cell", "Splitter", "Weights", "Zero Negative (ReLU)"]);
        assert_eq!(read_design(&editor.save()?)?.0.nodes.len(), 6);
        Ok(())
    }

    #[test]
    fn wire_anchors_are_saved_and_reopened() -> anyhow::Result<()> {
        let (saved, [first, _, combine, _, _, _]) = saved_design()?;
        let mut editor = ModelEditor::open(&saved)?;
        let anchors = vec![Vec2::new(10.0, 20.0), Vec2::new(-5.5, 300.0)];
        editor.tiles
            .iter_mut()
            .find(|tile| tile.tile_id() == first)
            .context("no first tile")?
            .set_anchors(port_id(Side::Output, input_cell::OUTPUT), combine, port_id(Side::Input, combine::input_port(0)), anchors.clone())?;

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
            assert_eq!(serde_json::to_value(&saved)?, serde_json::to_value(&original)?, "{}", path.display());
            assert!(!design_schema(&saved)?.inputs.is_empty(), "{} has no input columns", path.display());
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

        assert_eq!(design_schema(&editor.design()?)?, DesignSchema {
            inputs: vec![entry("x", DataType::Decimal), entry("y", DataType::Decimal)],
            outputs: vec![entry("label", DataType::Enum)]
        });
        Ok(())
    }

    #[test]
    fn the_overlay_is_drawn_natively() {
        assert!(ModelEditor::default().overlay().is_some());
    }

    #[test]
    fn removed_tiles_are_left_out_of_the_design() -> anyhow::Result<()> {
        let (saved, [_, second, combine, _, _, _]) = saved_design()?;
        let mut editor = ModelEditor::open(&saved)?;

        // the node graph disconnects wires into a tile before removing it, wires out of it go with it
        editor.remove_tile(second)?;

        let (design, _) = read_design(&editor.save()?)?;
        assert!(!design.nodes.contains_key(&second));
        assert_eq!(sources(&design, combine).len(), 1);
        assert!(editor.remove_tile(second).is_err());
        Ok(())
    }
}
