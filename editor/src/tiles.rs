use std::{collections::BTreeMap, sync::{Arc, atomic::{AtomicU64, Ordering}}};

use deltos::theme::Theme;
use deltos_node_graphs::{editor::{property_choice, property_field}, tiles::{IOButton, NodeGraphTile, Wire, WireRules, Wires}};
use gearbox::{anyhow::{self, Context}, glam::{Vec2, Vec4}, ui::{Node, SDFFont, UiBundle, px}};
use tutor_core::{
    data::DataStorage,
    nodes::{Params, PortSizes, input_column::{COLUMN_PARAM, DATA_TYPES, DATA_TYPE_PARAM, parse_data_type}, registry::NodeType}
};
use uuid::Uuid;

/// Stable ID of the node type that reads a data sheet column.
pub const INPUT_NODE: &str = "InputColumn";

/// Stable ID of the node type that predicts a data sheet column.
pub const OUTPUT_NODE: &str = "OutputColumn";

/// Marks the IDs of input port buttons, kept in the high half of the ID.
const INPUT_PORT_TAG: u64 = 1;

/// Marks the IDs of output port buttons, kept in the high half of the ID.
const OUTPUT_PORT_TAG: u64 = 2;

/// Counts connections across every graph, so the sources of an input port can be put back in
/// the order they were connected, which is the order a model joins them in.
static NEXT_WIRE: AtomicU64 = AtomicU64::new(0);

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

/// The button ID of the port named `name` on `side`.  Worked out from the name alone, so it is
/// the same every time the ports are listed, whatever other ports the node has.
pub fn port_id(side: Side, name: &str) -> Uuid {
    // FNV-1a, which unlike the std hasher is the same on every run and platform
    let hash = name
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3));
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
/// * output: Name of the output port the wire leaves from.
/// * wire: The input port the wire ends at.
/// * order: When the wire was connected, lower first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortWire {
    pub output: &'static str,
    pub wire: Wire,
    pub order: u64
}

/// A tile drawing one node of a graph design: its registered node type, params, and the wires
/// out of its output ports.
///
/// Fields:
/// * tile_id: ID of the tile, which is the ID of its node in the design.
/// * node_type: The node's registered type, which lists its params and ports.
/// * params: Params changed from their defaults, keyed by param name.
/// * position: Where the tile is drawn, in logical pixels from the graph's top left.
/// * wires: The wires out of the tile's output ports.
#[derive(Debug)]
pub struct NodeTile {
    tile_id: Uuid,
    node_type: &'static NodeType,
    params: BTreeMap<String, DataStorage>,
    position: Vec2,
    wires: Vec<PortWire>
}

impl NodeTile {
    /// Creates an unconnected tile for a node of `node_type`, with the given changed params.
    ///
    /// # Errors
    /// * `node_type` takes no param named in `params`.
    pub fn new(
        tile_id: Uuid,
        node_type: &'static NodeType,
        params: BTreeMap<String, DataStorage>,
        position: Vec2
    ) -> anyhow::Result<Self> {
        let available = (node_type.available_params)();
        if let Some(name) = params.keys().find(|name| !available.contains_key(name.as_str())) {
            anyhow::bail!("{} nodes have no param {name}", node_type.display_name);
        }
        Ok(Self { tile_id, node_type, params, position, wires: Vec::new() })
    }

    /// The node's registered type.
    pub fn node_type(&self) -> &'static NodeType { self.node_type }

    /// Params changed from their defaults, keyed by param name.
    pub fn params(&self) -> &BTreeMap<String, DataStorage> { &self.params }

    /// The wires out of the tile's output ports.
    pub fn wires(&self) -> &[PortWire] { &self.wires }

    /// Every param, its changed value or else its default, keyed by the node type's own names.
    fn all_params(&self) -> Params {
        (self.node_type.available_params)()
            .into_iter()
            .map(|(name, param)| {
                let value = self.params
                    .get(name)
                    .unwrap_or(param.default_data())
                    .clone();
                (name, value)
            })
            .collect()
    }

    /// Every input port as its name and display name, sorted by name.  A node whose ports can't
    /// be listed from its params has none, so its tile still draws.
    pub fn input_ports(&self) -> Vec<(&'static str, String)> {
        let Ok(inputs) = (self.node_type.inputs)(&self.all_params()) else { return Vec::new() };
        let mut ports = inputs
            .into_iter()
            .map(|(name, input)| (name, input.display_name().clone()))
            .collect::<Vec<_>>();
        ports.sort();
        ports
    }

    /// Every output port as its name and display name, sorted by name.  Widths aren't known until
    /// the graph is built, so the ports are listed as if every input port were empty.
    pub fn output_ports(&self) -> Vec<(&'static str, String)> {
        let params = self.all_params();
        let Ok(inputs) = (self.node_type.inputs)(&params) else { return Vec::new() };
        let sizes = inputs
            .into_keys()
            .map(|name| (name, 0))
            .collect::<PortSizes>();
        let Ok(outputs) = (self.node_type.outputs)(&params, &sizes) else { return Vec::new() };
        let mut ports = outputs
            .into_iter()
            .map(|(name, output)| (name, output.display_name().clone()))
            .collect::<Vec<_>>();
        ports.sort();
        ports
    }

    /// The name of this tile's port on `side` whose button is `id`, if it has one.
    pub fn port_name(&self, side: Side, id: Uuid) -> Option<&'static str> {
        let ports = match side {
            Side::Input => self.input_ports(),
            Side::Output => self.output_ports()
        };
        ports
            .into_iter()
            .map(|(name, _)| name)
            .find(|name| port_id(side, name) == id)
    }

    /// Every param's display name, param name, and value as text, in display name order.
    fn param_values(&self) -> Vec<(String, &'static str, String)> {
        let available = (self.node_type.available_params)();
        let mut values = self
            .all_params()
            .into_iter()
            .filter_map(|(name, value)| {
                let display_name = available.get(name)?.display_name().clone();
                Some((display_name, name, value_text(&value)))
            })
            .collect::<Vec<_>>();
        values.sort();
        values
    }
}

impl NodeGraphTile for NodeTile {
    fn tile_id(&self) -> Uuid { self.tile_id }

    /// The node type's display name, followed by the column of a column node once it is set.
    fn title(&self) -> String {
        match self.params.get(COLUMN_PARAM) {
            Some(DataStorage::Enum(column)) if !column.is_empty() => format!("{}: {column}", self.node_type.display_name),
            _ => self.node_type.display_name.to_string()
        }
    }

    fn position(&self) -> Vec2 { self.position }

    fn color(&self, theme: &Theme) -> Vec4 {
        match self.node_type.name {
            INPUT_NODE => theme.blue,
            OUTPUT_NODE => theme.green,
            _ => theme.orange
        }
    }

    fn set_position(&mut self, position: Vec2) {
        self.position = position;
    }

    fn connect(&mut self, output_button_id: Uuid, input_tile_id: Uuid, input_button_id: Uuid) -> anyhow::Result<()> {
        let output = self
            .port_name(Side::Output, output_button_id)
            .with_context(|| format!("{} has no output with ID {output_button_id}", self.title()))?;
        anyhow::ensure!(input_tile_id != self.tile_id, "A node can't read from itself");
        anyhow::ensure!(is_side(input_button_id, Side::Input), "{input_button_id} isn't an input port");

        let order = NEXT_WIRE.fetch_add(1, Ordering::Relaxed);
        self.wires.push(PortWire { output, wire: Wire::new(input_tile_id, input_button_id), order });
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

    /// Every input port, each taking any number of wires that are joined in connection order.
    fn inputs(&self, theme: &Theme) -> Vec<IOButton> {
        self.input_ports()
            .into_iter()
            .map(|(name, display_name)| IOButton::new(port_id(Side::Input, name), display_name, theme.blue, WireRules::Multi))
            .collect()
    }

    fn outputs(&self, theme: &Theme) -> Vec<(IOButton, Wires)> {
        self.output_ports()
            .into_iter()
            .map(|(name, display_name)| {
                let wires = self.wires
                    .iter()
                    .filter(|wire| wire.output == name)
                    .map(|wire| wire.wire.clone())
                    .collect();
                (IOButton::new(port_id(Side::Output, name), display_name, theme.purple, WireRules::Multi), Wires::new(wires))
            })
            .collect()
    }

    /// Every param by its display name, or nothing for a node type without params.  A column's
    /// data type is chosen from a list, every other param is typed in.
    fn body(&self, theme: &Theme, font: &Arc<SDFFont>) -> Option<UiBundle> {
        let data_types = DATA_TYPES.map(|(_, name)| name.to_string());
        let fields = self
            .param_values()
            .into_iter()
            .map(|(display_name, name, value)| match name {
                DATA_TYPE_PARAM => property_choice(theme, font, self.tile_id, &display_name, &value, &data_types),
                _ => property_field(theme, font, self.tile_id, &display_name, &value)
            })
            .collect::<Vec<_>>();
        if fields.is_empty() { return None }
        Some(UiBundle::new(Node::column().gap(px(6.0))).children(fields))
    }

    /// Sets the param whose display name is `name`, read as the same kind of value as its
    /// default.
    fn set_property(&mut self, name: &str, value: &str) -> anyhow::Result<()> {
        let (param, default) = (self.node_type.available_params)()
            .into_iter()
            .find(|(_, param)| param.display_name() == name)
            .map(|(param, available)| (param, available.default_data().clone()))
            .with_context(|| format!("{} has no property {name}", self.title()))?;
        let text = value.trim();
        let parsed = match default {
            DataStorage::Integer(_) => DataStorage::Integer(text
                .parse()
                .with_context(|| format!("{name} must be a whole number"))?),
            DataStorage::Decimal(_) => DataStorage::Decimal(text
                .parse()
                .with_context(|| format!("{name} must be a number"))?),
            DataStorage::Enum(_) if param == DATA_TYPE_PARAM => {
                parse_data_type(text)?;
                DataStorage::Enum(text.to_string())
            }
            DataStorage::Enum(_) => DataStorage::Enum(text.to_string()),
            DataStorage::ColorHex { .. } => anyhow::bail!("{name} can't be edited as text")
        };
        self.params.insert(param.to_string(), parsed);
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

    use tutor_core::nodes::{INPUT_PORT, OUTPUT_PORT, registry::node_type};

    /// A tile of the node type registered as `name`.
    fn tile(name: &str) -> anyhow::Result<NodeTile> {
        NodeTile::new(Uuid::new_v4(), node_type(name)?, BTreeMap::new(), Vec2::ZERO)
    }

    /// The value shown for the property `name` of `tile`.
    fn property(tile: &NodeTile, name: &str) -> Option<String> {
        tile
            .param_values()
            .into_iter()
            .find(|(display_name, _, _)| display_name == name)
            .map(|(_, _, value)| value)
    }

    #[test]
    fn port_ids_are_stable_and_tell_sides_apart() {
        assert_eq!(port_id(Side::Input, "input"), port_id(Side::Input, "input"));
        assert_ne!(port_id(Side::Input, "input"), port_id(Side::Input, "output"));
        assert_ne!(port_id(Side::Input, "input"), port_id(Side::Output, "input"));
        assert!(is_side(port_id(Side::Output, "x"), Side::Output));
        assert!(!is_side(port_id(Side::Output, "x"), Side::Input));
    }

    #[test]
    fn ports_come_from_the_node_type_with_their_display_names() -> anyhow::Result<()> {
        let theme = Theme::default();
        let names = |buttons: Vec<IOButton>| buttons
            .iter()
            .map(|button| button.name().clone())
            .collect::<Vec<_>>();

        let input = tile(INPUT_NODE)?;
        let output = tile(OUTPUT_NODE)?;
        let weights = tile("Weights")?;

        assert!(input.inputs(&theme).is_empty());
        assert_eq!(names(output.inputs(&theme)), ["Scores"]);
        assert_eq!(names(weights.inputs(&theme)), ["Input"]);
        assert_eq!(weights.port_name(Side::Input, port_id(Side::Input, INPUT_PORT)), Some(INPUT_PORT));
        assert_eq!(weights.port_name(Side::Output, port_id(Side::Output, OUTPUT_PORT)), Some(OUTPUT_PORT));
        assert_eq!(weights.port_name(Side::Input, port_id(Side::Output, OUTPUT_PORT)), None);
        Ok(())
    }

    #[test]
    fn only_node_types_with_params_get_a_body() -> anyhow::Result<()> {
        let theme = Theme::default();
        let font = Arc::new(SDFFont::new(include_bytes!("../../../Deltos/core/fonts/BlexMonoNerdFontMono-Regular.ttf"))?);

        assert!(tile("Weights")?.body(&theme, &font).is_some());
        assert!(tile("ZeroNegative")?.body(&theme, &font).is_none());
        Ok(())
    }

    #[test]
    fn params_are_shown_and_set_by_display_name() -> anyhow::Result<()> {
        let mut tile = tile("Weights")?;
        assert_eq!(property(&tile, "Depth").as_deref(), Some("1"));

        tile.set_property("Depth", " 5 ")?;
        tile.set_property("Weight Decay", "0.25")?;

        assert_eq!(property(&tile, "Depth").as_deref(), Some("5"));
        assert_eq!(tile.params().get("weight_decay"), Some(&DataStorage::Decimal(0.25)));
        Ok(())
    }

    #[test]
    fn invalid_values_leave_the_params_unchanged() -> anyhow::Result<()> {
        let mut tile = tile("Weights")?;

        assert!(tile.set_property("Depth", "abc").is_err());
        assert!(tile.set_property("Depth", "1.5").is_err());
        assert!(tile.set_property("missing", "1").is_err());

        assert!(tile.params().is_empty());
        Ok(())
    }

    #[test]
    fn column_nodes_take_a_column_and_are_titled_by_it() -> anyhow::Result<()> {
        let mut tile = tile(OUTPUT_NODE)?;

        tile.set_property("Column", "species")?;
        tile.set_property("Data Type", "Enum")?;

        assert_eq!(tile.params().get("column"), Some(&DataStorage::Enum("species".into())));
        assert_eq!(tile.title(), "Output Column: species");
        tile.set_property("Column", "")?;
        assert_eq!(tile.title(), "Output Column");
        Ok(())
    }

    #[test]
    fn every_listed_data_type_can_be_chosen() -> anyhow::Result<()> {
        let theme = Theme::default();
        let font = Arc::new(SDFFont::new(include_bytes!("../../../Deltos/core/fonts/BlexMonoNerdFontMono-Regular.ttf"))?);
        let mut tile = tile(INPUT_NODE)?;
        assert!(tile.body(&theme, &font).is_some());

        for (_, name) in DATA_TYPES {
            tile.set_property("Data Type", name)?;
            assert_eq!(property(&tile, "Data Type").as_deref(), Some(name));
        }
        Ok(())
    }

    #[test]
    fn unknown_data_types_are_refused() -> anyhow::Result<()> {
        let mut tile = tile(INPUT_NODE)?;

        assert!(tile.set_property("Data Type", "Float").is_err());

        assert_eq!(property(&tile, "Data Type").as_deref(), Some("Decimal"));
        Ok(())
    }

    #[test]
    fn wires_only_run_from_outputs_to_inputs_in_connection_order() -> anyhow::Result<()> {
        let mut tile = tile("Weights")?;
        let (first, second) = (Uuid::new_v4(), Uuid::new_v4());
        let (output, input) = (port_id(Side::Output, OUTPUT_PORT), port_id(Side::Input, INPUT_PORT));

        assert!(tile.connect(input, first, input).is_err());
        assert!(tile.connect(output, first, output).is_err());
        assert!(tile.connect(output, tile.tile_id(), input).is_err());
        tile.connect(output, second, input)?;
        tile.connect(output, first, input)?;

        assert_eq!(tile.wires()[0].wire, Wire::new(second, input));
        assert!(tile.wires()[0].order < tile.wires()[1].order);
        tile.disconnect(output, second, input)?;
        assert_eq!(tile.wires().len(), 1);
        assert!(tile.disconnect(output, second, input).is_err());
        Ok(())
    }

    #[test]
    fn unknown_params_are_refused() -> anyhow::Result<()> {
        let params = [("nope".to_string(), DataStorage::Integer(1))].into_iter().collect();

        assert!(NodeTile::new(Uuid::new_v4(), node_type("Weights")?, params, Vec2::ZERO).is_err());
        Ok(())
    }
}
