use std::{collections::BTreeMap, sync::Arc};

use deltos::theme::Theme;
use deltos_node_graphs::{editor::{property_choice, property_field}, tiles::{IOButton, NodeGraphTile, Wire, WireRules, Wires}};
use gearbox::{anyhow::{self, Context}, glam::{Vec2, Vec4}, ui::{Node, SDFFont, UiBundle, px}};
use tutor_core::{
    data::DataStorage,
    graph::GraphNodeType,
    nodes::{Parameter, Params, input_cell::{self, InputColumnNode}, output_cell::{self, OutputColumnNode}, registry::NodeType}
};
use uuid::Uuid;

/// Marks the IDs of input port buttons, kept in the high half of the ID.
const INPUT_PORT_TAG: u64 = 1;

/// Marks the IDs of output port buttons, kept in the high half of the ID.
const OUTPUT_PORT_TAG: u64 = 2;

/// Which side of a tile a port is on.
///
/// Variants:
/// * Input: A port data flows into, on the tile's left.
/// * Output: A port data flows out of, on the tile's right.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Input,
    Output
}

/// The button ID of the port `port` on `side`.  Worked out from the port alone, so it is the same
/// every time the ports are listed, whatever other ports the node has.
pub fn port_id(side: Side, port: Uuid) -> Uuid {
    // FNV-1a, which unlike the std hasher is the same on every run and platform
    let hash = port
        .as_bytes()
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3));
    let tag = match side {
        Side::Input => INPUT_PORT_TAG,
        Side::Output => OUTPUT_PORT_TAG
    };
    Uuid::from_u64_pair(tag, hash)
}

/// Whether `id` is the button of a port on `side`.
fn is_side(id: Uuid, side: Side) -> bool {
    let tag = match side {
        Side::Input => INPUT_PORT_TAG,
        Side::Output => OUTPUT_PORT_TAG
    };
    id.as_u64_pair().0 == tag
}

/// A wire out of one of a tile's output ports.
///
/// Fields:
/// * output: The output port the wire leaves from.
/// * wire: The input port the wire ends at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortWire {
    pub output: Uuid,
    pub wire: Wire
}

/// A tile drawing one node of a graph design: its registered node type, params, and the wires
/// out of its output ports.
///
/// Fields:
/// * tile_id: ID of the tile, which is the ID of its node in the design.
/// * node_type: The node's registered type, which lists its params and ports.
/// * params: Params changed from their defaults, keyed by param ID.
/// * position: Where the tile is drawn, in logical pixels from the graph's top left.
/// * wires: The wires out of the tile's output ports.
#[derive(Debug)]
pub struct NodeTile {
    tile_id: Uuid,
    node_type: &'static NodeType,
    params: BTreeMap<Uuid, DataStorage>,
    position: Vec2,
    wires: Vec<PortWire>
}

impl NodeTile {
    /// Creates an unconnected tile for a node of `node_type`, with the given changed params.
    ///
    /// # Errors
    /// * `node_type` takes no param in `params`.
    pub fn new(
        tile_id: Uuid,
        node_type: &'static NodeType,
        params: BTreeMap<Uuid, DataStorage>,
        position: Vec2
    ) -> anyhow::Result<Self> {
        let tile = Self { tile_id, node_type, params, position, wires: Vec::new() };
        let available = tile.available_params();
        if let Some(param) = tile.params.keys().find(|param| !available.contains_key(param)) {
            anyhow::bail!("{} nodes have no param {param}", node_type.display_name);
        }
        Ok(tile)
    }

    /// The node's registered type.
    pub fn node_type(&self) -> &'static NodeType { self.node_type }

    /// Params changed from their defaults, keyed by param ID.
    pub fn params(&self) -> &BTreeMap<Uuid, DataStorage> { &self.params }

    /// The wires out of the tile's output ports.
    pub fn wires(&self) -> &[PortWire] { &self.wires }

    /// Every param the node type takes with this tile's changed params, keyed by param ID.
    fn available_params(&self) -> std::collections::HashMap<Uuid, Parameter> {
        let changed: Params = self.params
            .iter()
            .map(|(param, value)| (*param, value.clone()))
            .collect();
        (self.node_type.available_params)(&changed)
            .into_iter()
            .collect()
    }

    /// Every param, its changed value or else its default, keyed by param ID.
    fn all_params(&self) -> Params {
        self.available_params()
            .into_iter()
            .map(|(param, available)| {
                let value = self.params
                    .get(&param)
                    .unwrap_or(available.default_data())
                    .clone();
                (param, value)
            })
            .collect()
    }

    /// Every input port as its ID and display name, sorted by display name.  A node whose ports
    /// can't be listed from its params has none, so its tile still draws.
    pub fn input_ports(&self) -> Vec<(Uuid, String)> {
        let Ok(inputs) = (self.node_type.inputs)(&self.all_params()) else { return Vec::new() };
        let mut ports = inputs
            .into_iter()
            .map(|(port, input)| (port, input.display_name().clone()))
            .collect::<Vec<_>>();
        ports.sort_by(|a, b| (&a.1, a.0).cmp(&(&b.1, b.0)));
        ports
    }

    /// Every output port as its ID and display name, sorted by display name.  Widths aren't known
    /// until the graph is built, so the ports are listed as if every input port were empty.
    pub fn output_ports(&self) -> Vec<(Uuid, String)> {
        let params = self.all_params();
        let Ok(inputs) = (self.node_type.inputs)(&params) else { return Vec::new() };
        let sizes = inputs
            .into_keys()
            .map(|port| (port, 0))
            .collect();
        let Ok(outputs) = (self.node_type.outputs)(&params, &sizes) else { return Vec::new() };
        let mut ports = outputs
            .into_iter()
            .map(|(port, output)| (port, output.display_name().clone()))
            .collect::<Vec<_>>();
        ports.sort_by(|a, b| (&a.1, a.0).cmp(&(&b.1, b.0)));
        ports
    }

    /// This tile's port on `side` whose button is `id`, if it has one.
    pub fn port(&self, side: Side, id: Uuid) -> Option<Uuid> {
        let ports = match side {
            Side::Input => self.input_ports(),
            Side::Output => self.output_ports()
        };
        ports
            .into_iter()
            .map(|(port, _)| port)
            .find(|port| port_id(side, *port) == id)
    }

    /// Every param's display name, ID, value as text, and choices if it has any, in display name
    /// order.
    fn param_values(&self) -> Vec<(String, Uuid, String, Option<Vec<String>>)> {
        let mut values = self
            .available_params()
            .into_iter()
            .map(|(param, available)| {
                let value = self.params
                    .get(&param)
                    .unwrap_or(available.default_data());
                (available.display_name().clone(), param, value_text(value), available.choices().clone())
            })
            .collect::<Vec<_>>();
        values.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
        values
    }
}

impl NodeGraphTile for NodeTile {
    fn tile_id(&self) -> Uuid { self.tile_id }

    /// The node type's display name, followed by the column of a column node once it is set.
    fn title(&self) -> String {
        let column = self.params
            .get(&input_cell::COLUMN_PARAM)
            .or_else(|| self.params.get(&output_cell::COLUMN_PARAM));
        match column {
            Some(DataStorage::Enum(column)) if !column.is_empty() => format!("{}: {column}", self.node_type.display_name),
            _ => self.node_type.display_name.to_string()
        }
    }

    fn position(&self) -> Vec2 { self.position }

    fn color(&self, theme: &Theme) -> Vec4 {
        if self.node_type.id == InputColumnNode::type_id() {
            theme.blue
        } else if self.node_type.id == OutputColumnNode::type_id() {
            theme.green
        } else {
            theme.orange
        }
    }

    fn set_position(&mut self, position: Vec2) {
        self.position = position;
    }

    fn connect(&mut self, output_button_id: Uuid, input_tile_id: Uuid, input_button_id: Uuid) -> anyhow::Result<()> {
        let output = self
            .port(Side::Output, output_button_id)
            .with_context(|| format!("{} has no output with ID {output_button_id}", self.title()))?;
        anyhow::ensure!(input_tile_id != self.tile_id, "A node can't read from itself");
        anyhow::ensure!(is_side(input_button_id, Side::Input), "{input_button_id} isn't an input port");

        // an output port feeds one input, so a new wire replaces the old one
        self.wires.retain(|existing| existing.output != output);
        self.wires.push(PortWire { output, wire: Wire::new(input_tile_id, input_button_id) });
        Ok(())
    }

    fn disconnect(&mut self, output_button_id: Uuid, input_tile_id: Uuid, input_button_id: Uuid) -> anyhow::Result<()> {
        let wire = Wire::new(input_tile_id, input_button_id);
        let index = self.wires
            .iter()
            .position(|existing| port_id(Side::Output, existing.output) == output_button_id && existing.wire == wire)
            .with_context(|| format!("{} isn't connected to input {input_button_id}", self.title()))?;
        self.wires.remove(index);
        Ok(())
    }

    /// Keeps the anchors on the wire, so they are drawn and saved with it.
    fn set_anchors(&mut self, output_button_id: Uuid, input_tile_id: Uuid, input_button_id: Uuid, anchors: Vec<Vec2>) -> anyhow::Result<()> {
        let wire = Wire::new(input_tile_id, input_button_id);
        let title = self.title();
        self.wires
            .iter_mut()
            .find(|existing| port_id(Side::Output, existing.output) == output_button_id && existing.wire == wire)
            .with_context(|| format!("{title} isn't connected to input {input_button_id}"))?
            .wire
            .set_anchors(anchors);
        Ok(())
    }

    /// Every input port, each taking one wire.  Several outputs are joined with a Combine node.
    fn inputs(&self, theme: &Theme) -> Vec<IOButton> {
        self.input_ports()
            .into_iter()
            .map(|(port, display_name)| IOButton::new(port_id(Side::Input, port), display_name, theme.blue, WireRules::Single))
            .collect()
    }

    /// Every output port, each feeding one wire.  An output is cut between several inputs with a
    /// Splitter node.
    fn outputs(&self, theme: &Theme) -> Vec<(IOButton, Wires)> {
        self.output_ports()
            .into_iter()
            .map(|(port, display_name)| {
                let wires = self.wires
                    .iter()
                    .filter(|wire| wire.output == port)
                    .map(|wire| wire.wire.clone())
                    .collect();
                (IOButton::new(port_id(Side::Output, port), display_name, theme.purple, WireRules::Single), Wires::new(wires))
            })
            .collect()
    }

    /// Every param by its display name, or nothing for a node type without params.  Params with
    /// choices, such as a column's data type, are chosen from a list, every other param is typed in.
    fn body(&self, theme: &Theme, font: &Arc<SDFFont>) -> Option<UiBundle> {
        let fields = self
            .param_values()
            .into_iter()
            .map(|(display_name, _, value, choices)| match choices {
                Some(choices) => property_choice(theme, font, self.tile_id, &display_name, &value, &choices),
                None => property_field(theme, font, self.tile_id, &display_name, &value)
            })
            .collect::<Vec<_>>();
        if fields.is_empty() { return None }
        Some(UiBundle::new(Node::column().gap(px(6.0))).children(fields))
    }

    /// Sets the param whose display name is `name`, read as the same kind of value as its
    /// default.  Params the node no longer takes afterwards, such as the settings of a removed
    /// output, are dropped.
    fn set_property(&mut self, name: &str, value: &str) -> anyhow::Result<()> {
        let (param, available) = self
            .available_params()
            .into_iter()
            .find(|(_, param)| param.display_name() == name)
            .with_context(|| format!("{} has no property {name}", self.title()))?;
        let text = value.trim();
        let parsed = match available.default_data() {
            DataStorage::Integer(_) => DataStorage::Integer(text
                .parse()
                .with_context(|| format!("{name} must be a whole number"))?),
            DataStorage::Decimal(_) => DataStorage::Decimal(text
                .parse()
                .with_context(|| format!("{name} must be a number"))?),
            DataStorage::Enum(_) => {
                if let Some(choices) = available.choices() {
                    anyhow::ensure!(choices.iter().any(|choice| choice == text), "{name} must be one of {}", choices.join(", "));
                }
                DataStorage::Enum(text.to_string())
            }
            DataStorage::ColorHex { .. } => anyhow::bail!("{name} can't be edited as text")
        };
        self.params.insert(param, parsed);

        let available = self.available_params();
        self.params.retain(|param, _| available.contains_key(param));
        Ok(())
    }
}

/// A param's value as the text its property field shows.
fn value_text(value: &DataStorage) -> String {
    match value {
        DataStorage::Decimal(number) => number.to_string(),
        DataStorage::Integer(number) => number.to_string(),
        DataStorage::Enum(text) => text.clone(),
        DataStorage::ColorHex { r, g, b, a } => format!("{r}, {g}, {b}, {a}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use tutor_core::nodes::{
        input_cell::DATA_TYPES,
        splitter::{self, SplitterNode},
        weights::{self, WeightsNode},
        zero_neg::ZeroNegativeNode
    };

    /// A tile of the node type registered as `id`.
    fn tile(id: Uuid) -> anyhow::Result<NodeTile> {
        NodeTile::new(Uuid::new_v4(), NodeType::find(id)?, BTreeMap::new(), Vec2::ZERO)
    }

    /// The value shown for the property `name` of `tile`.
    fn property(tile: &NodeTile, name: &str) -> Option<String> {
        tile
            .param_values()
            .into_iter()
            .find(|(display_name, ..)| display_name == name)
            .map(|(_, _, value, _)| value)
    }

    #[test]
    fn port_ids_are_stable_and_tell_sides_apart() {
        let (first, second) = (Uuid::new_v4(), Uuid::new_v4());

        assert_eq!(port_id(Side::Input, first), port_id(Side::Input, first));
        assert_ne!(port_id(Side::Input, first), port_id(Side::Input, second));
        assert_ne!(port_id(Side::Input, first), port_id(Side::Output, first));
        assert!(is_side(port_id(Side::Output, first), Side::Output));
        assert!(!is_side(port_id(Side::Output, first), Side::Input));
    }

    #[test]
    fn ports_come_from_the_node_type_with_their_display_names() -> anyhow::Result<()> {
        let theme = Theme::default();
        let names = |buttons: Vec<IOButton>| buttons
            .iter()
            .map(|button| button.name().clone())
            .collect::<Vec<_>>();

        let input = tile(InputColumnNode::type_id())?;
        let output = tile(OutputColumnNode::type_id())?;
        let weights = tile(WeightsNode::type_id())?;

        assert!(input.inputs(&theme).is_empty());
        assert_eq!(names(output.inputs(&theme)), ["Scores"]);
        assert_eq!(names(weights.inputs(&theme)), ["Input"]);
        assert_eq!(weights.port(Side::Input, port_id(Side::Input, weights::INPUT)), Some(weights::INPUT));
        assert_eq!(weights.port(Side::Output, port_id(Side::Output, weights::OUTPUT)), Some(weights::OUTPUT));
        assert_eq!(weights.port(Side::Input, port_id(Side::Output, weights::OUTPUT)), None);
        Ok(())
    }

    #[test]
    fn only_node_types_with_params_get_a_body() -> anyhow::Result<()> {
        let theme = Theme::default();
        let font = Arc::new(SDFFont::new(include_bytes!("../../../Deltos/core/fonts/BlexMonoNerdFontMono-Regular.ttf"))?);

        assert!(tile(WeightsNode::type_id())?.body(&theme, &font).is_some());
        assert!(tile(ZeroNegativeNode::type_id())?.body(&theme, &font).is_none());
        Ok(())
    }

    #[test]
    fn params_are_shown_and_set_by_display_name() -> anyhow::Result<()> {
        let mut tile = tile(WeightsNode::type_id())?;
        assert_eq!(property(&tile, "Depth").as_deref(), Some("1"));

        tile.set_property("Depth", " 5 ")?;
        tile.set_property("Weight Decay", "0.25")?;

        assert_eq!(property(&tile, "Depth").as_deref(), Some("5"));
        assert_eq!(tile.params().get(&weights::WEIGHT_DECAY_PARAM), Some(&DataStorage::Decimal(0.25)));
        Ok(())
    }

    #[test]
    fn invalid_values_leave_the_params_unchanged() -> anyhow::Result<()> {
        let mut tile = tile(WeightsNode::type_id())?;

        assert!(tile.set_property("Depth", "abc").is_err());
        assert!(tile.set_property("Depth", "1.5").is_err());
        assert!(tile.set_property("missing", "1").is_err());

        assert!(tile.params().is_empty());
        Ok(())
    }

    #[test]
    fn column_nodes_take_a_column_and_are_titled_by_it() -> anyhow::Result<()> {
        let mut tile = tile(OutputColumnNode::type_id())?;

        tile.set_property("Column", "species")?;
        tile.set_property("Data Type", "Enum")?;

        assert_eq!(tile.params().get(&output_cell::COLUMN_PARAM), Some(&DataStorage::Enum("species".into())));
        assert_eq!(tile.title(), "Output Cell: species");
        tile.set_property("Column", "")?;
        assert_eq!(tile.title(), "Output Cell");
        Ok(())
    }

    #[test]
    fn every_listed_data_type_can_be_chosen() -> anyhow::Result<()> {
        let theme = Theme::default();
        let font = Arc::new(SDFFont::new(include_bytes!("../../../Deltos/core/fonts/BlexMonoNerdFontMono-Regular.ttf"))?);
        let mut tile = tile(InputColumnNode::type_id())?;
        assert!(tile.body(&theme, &font).is_some());

        for (_, name) in DATA_TYPES {
            tile.set_property("Data Type", name)?;
            assert_eq!(property(&tile, "Data Type").as_deref(), Some(name));
        }
        Ok(())
    }

    #[test]
    fn unknown_data_types_are_refused() -> anyhow::Result<()> {
        let mut tile = tile(InputColumnNode::type_id())?;

        assert!(tile.set_property("Data Type", "Float").is_err());

        assert_eq!(property(&tile, "Data Type").as_deref(), Some("Decimal"));
        Ok(())
    }

    #[test]
    fn splitter_outputs_follow_the_output_count() -> anyhow::Result<()> {
        let mut tile = tile(SplitterNode::type_id())?;
        assert_eq!(tile.output_ports().len(), 2);
        assert!(property(&tile, "Output 2 Data Type").is_some());

        tile.set_property("Output 2 Data Type", "Integer")?;
        tile.set_property("Outputs", "3")?;
        assert_eq!(tile.output_ports().len(), 3);
        assert_eq!(property(&tile, "Output 3 Data Type").as_deref(), Some("Decimal"));

        // settings of removed outputs are dropped
        tile.set_property("Outputs", "1")?;
        assert_eq!(tile.output_ports().len(), 1);
        assert!(!tile.params().contains_key(&splitter::data_type_param(1)));
        Ok(())
    }

    #[test]
    fn outputs_feed_one_input_at_a_time() -> anyhow::Result<()> {
        let mut tile = tile(WeightsNode::type_id())?;
        let (first, second) = (Uuid::new_v4(), Uuid::new_v4());
        let (output, input) = (port_id(Side::Output, weights::OUTPUT), port_id(Side::Input, weights::INPUT));

        assert!(tile.connect(input, first, input).is_err());
        assert!(tile.connect(output, first, output).is_err());
        assert!(tile.connect(output, tile.tile_id(), input).is_err());
        tile.connect(output, second, input)?;
        tile.connect(output, first, input)?;

        assert_eq!(tile.wires().len(), 1);
        assert_eq!(tile.wires()[0].wire, Wire::new(first, input));
        tile.disconnect(output, first, input)?;
        assert!(tile.wires().is_empty());
        assert!(tile.disconnect(output, first, input).is_err());
        Ok(())
    }

    #[test]
    fn unknown_params_are_refused() -> anyhow::Result<()> {
        let params = [(Uuid::new_v4(), DataStorage::Integer(1))].into_iter().collect();

        assert!(NodeTile::new(Uuid::new_v4(), NodeType::find(WeightsNode::type_id())?, params, Vec2::ZERO).is_err());
        Ok(())
    }
}
