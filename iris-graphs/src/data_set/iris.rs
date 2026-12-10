use tutor_core::{
    data::{DataSheet, DataStorage, DataType, Role, Schema}, graph::{GraphNodeType, design::{DesignGraph, DesignNode}}, hgface::{self, HGDataSet, HGValidationRules}, nodes::{combine::{self, CombineNode}, input_cell::{self, InputColumnNode}, output_cell::{self, OutputColumnNode}, weights::{self, WeightsNode}}
};

use crate::data_set::Chain;

pub(crate) fn schema() -> Schema {
    let mut schema = Schema::new();
    schema.push("SepalLengthCm", Role::Input, DataType::Decimal);
    schema.push("SepalWidthCm", Role::Input, DataType::Decimal);
    schema.push("PetalLengthCm", Role::Input, DataType::Decimal);
    schema.push("PetalWidthCm", Role::Input, DataType::Decimal);
    schema.push("Species", Role::Output, DataType::Enum);
    schema
}

pub(crate) async fn load_data() -> anyhow::Result<(DataSheet, DataSheet)> {
    let data_set = HGDataSet::new(
        "scikit-learn".into(),
        "iris".into(),
        Some(schema()),
        vec!["Iris.csv".into()],
        HGValidationRules::Interval { interval: 5 }
    );
    hgface::load_data_set(data_set).await
}

/// Builds an untrained graph with a single weights layer from the measurements to the species
/// scores.
pub(crate) fn design_model(_chain: Chain) -> anyhow::Result<DesignGraph> {
    let mut design = DesignGraph::new();

    // join the 4 measurements into one row
    let mut combine = DesignNode::from_type_id(CombineNode::type_id())?;
    combine.set_param(combine::COUNT_PARAM, DataStorage::Integer(4))?;
    let combine = design.insert(combine);

    // read every measurement into its own combine input
    let measurements = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"];
    for (index, column) in measurements.into_iter().enumerate() {
        let mut input = DesignNode::from_type_id(InputColumnNode::type_id())?;
        input.set_params([
            (input_cell::COLUMN_PARAM, DataStorage::Enum(column.into())),
            (input_cell::DATA_TYPE_PARAM, DataStorage::Enum("Decimal".into()))
        ].into_iter().collect())?;
        let input = design.insert(input);
        design.link(input, input_cell::OUTPUT, combine, combine::input_port(index))?;
    }

    // one score per species
    let mut scores = DesignNode::from_type_id(WeightsNode::type_id())?;
    scores.set_params([
        (weights::DEPTH_PARAM, DataStorage::Integer(3)),
        (weights::WEIGHT_DECAY_PARAM, DataStorage::Decimal(1e-2))
    ].into_iter().collect())?;
    let scores = design.insert(scores);
    design.link(combine, combine::OUTPUT, scores, weights::INPUT)?;

    // the species is picked from the scores
    let mut species = DesignNode::from_type_id(OutputColumnNode::type_id())?;
    species.set_params([
        (output_cell::COLUMN_PARAM, DataStorage::Enum("Species".into())),
        (output_cell::DATA_TYPE_PARAM, DataStorage::Enum("Enum".into()))
    ].into_iter().collect())?;
    let species = design.insert(species);
    design.link(scores, weights::OUTPUT, species, output_cell::INPUT)?;

    Ok(design)
}
