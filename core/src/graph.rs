//! Models built from a graph of [`ModelNode`](crate::nodes::ModelNode)s wired port to port, laid
//! out with a [`GraphDesigner`](designer::GraphDesigner) and built into a
//! [`GraphModel`](model::GraphModel).

use ahash::HashMap;
use anyhow::Context;
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use uuid::Uuid;

use crate::{data::DataStorage, nodes::{Params, registry::NodeType}};

pub mod designer;
pub mod model;

/// A readable name for a node, its type and the start of its ID, such as `Weights node 3f2a9c1e`.
pub(crate) fn describe_node(id: Uuid, node_type: &str) -> String {
    let short_id = id
        .simple()
        .to_string();
    format!("{node_type} node {}", &short_id[.. 8])
}

/// Every param of a node of `node_type`, its value in `values` or else the default, keyed by the
/// node type's own names.
///
/// # Errors
/// * `values` has a param the node type does not take.
pub(crate) fn static_params(node_type: &NodeType, values: &HashMap<String, DataStorage>) -> anyhow::Result<Params> {
    let available = (node_type.available_params)();
    let mut names = values
        .keys()
        .collect::<Vec<_>>();
    names.sort();
    if let Some(name) = names.into_iter().find(|name| !available.contains_key(name.as_str())) {
        anyhow::bail!("{} nodes have no param {name}", node_type.name);
    }

    Ok(available
        .into_iter()
        .map(|(name, param)| {
            let value = values
                .get(name)
                .unwrap_or(param.default_data())
                .clone();
            (name, value)
        })
        .collect())
}

/// The sources of one saved input port: a single source in version 1 files, a list after.
///
/// Variants:
/// * One: A version 1 port, fed by exactly one source.
/// * Many: Every source of the port, in connection order.
#[derive(Deserialize)]
#[serde(untagged)]
enum SavedSources<T> {
    One(T),
    Many(Vec<T>)
}

/// Reads saved input ports keyed by port name, each fed by one source (version 1) or a list of
/// sources.
pub(crate) fn port_sources<'de, D, M, T>(deserializer: D) -> Result<M, D::Error>
where
    D: Deserializer<'de>,
    M: FromIterator<(String, Vec<T>)>,
    T: Deserialize<'de>
{
    let saved = std::collections::BTreeMap::<String, SavedSources<T>>::deserialize(deserializer)?;
    Ok(saved
        .into_iter()
        .map(|(port, sources)| match sources {
            SavedSources::One(source) => (port, vec![source]),
            SavedSources::Many(sources) => (port, sources)
        })
        .collect())
}

/// Adds the `format` and `version` fields that mark a saved graph file to its json object.
///
/// # Errors
/// * `saved` is not a json object.
pub(crate) fn mark_format(saved: &mut Value, format: &str, version: u32) -> anyhow::Result<()> {
    let object = saved
        .as_object_mut()
        .context("saved graphs must be json objects")?;
    object.insert("format".into(), format.into());
    object.insert("version".into(), version.into());
    Ok(())
}

/// Checks a saved file's `format` and `version` fields before reading the rest, so files of the
/// wrong kind, the old layer based files, or files from newer versions fail with a clear error.
///
/// # Errors
/// * The file has no `format` field, a different format, or a version newer than `version`.
pub(crate) fn check_format(saved: &Value, format: &str, version: u32) -> anyhow::Result<()> {
    let Some(found) = saved.get("format") else {
        anyhow::bail!(
            "this is not a {format} file, it has no format field.  Files saved by the old layer based \
             Model or ModelDesigner cannot be read as graphs"
        );
    };
    anyhow::ensure!(found == format, "this is a {found} file, not a {format} file");

    let found_version = saved
        .get("version")
        .and_then(Value::as_u64)
        .context("the file has no version number")?;
    anyhow::ensure!(
        found_version <= u64::from(version),
        "the file is version {found_version} of {format}, but only up to version {version} can be read"
    );
    Ok(())
}
