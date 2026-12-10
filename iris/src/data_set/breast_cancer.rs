use tutor_core::{
    data::{DataSheet, DataType, Role, Schema},
    graph::design::DesignGraph,
    hgface::{self, HGDataSet, HGValidationRules},
    nodes::{combine::Combine, inputs::Input, outputs::Output, weights::Weights, zero_neg::ZeroNegative}
};

/// The columns of the breast cancer data sheet: every measurement as a decimal input, and the
/// `diagnosis` code as an enum output.
pub(crate) fn schema() -> Schema {
    let mut schema = Schema::new();
    schema.push("radius_mean", Role::Input, DataType::Decimal);
    schema.push("texture_mean", Role::Input, DataType::Decimal);
    schema.push("perimeter_mean", Role::Input, DataType::Decimal);
    schema.push("area_mean", Role::Input, DataType::Decimal);
    schema.push("smoothness_mean", Role::Input, DataType::Decimal);
    schema.push("compactness_mean", Role::Input, DataType::Decimal);
    schema.push("concavity_mean", Role::Input, DataType::Decimal);
    schema.push("concave points_mean", Role::Input, DataType::Decimal);
    schema.push("symmetry_mean", Role::Input, DataType::Decimal);
    schema.push("fractal_dimension_mean", Role::Input, DataType::Decimal);
    schema.push("radius_se", Role::Input, DataType::Decimal);
    schema.push("texture_se", Role::Input, DataType::Decimal);
    schema.push("perimeter_se", Role::Input, DataType::Decimal);
    schema.push("area_se", Role::Input, DataType::Decimal);
    schema.push("smoothness_se", Role::Input, DataType::Decimal);
    schema.push("compactness_se", Role::Input, DataType::Decimal);
    schema.push("concavity_se", Role::Input, DataType::Decimal);
    schema.push("concave points_se", Role::Input, DataType::Decimal);
    schema.push("symmetry_se", Role::Input, DataType::Decimal);
    schema.push("fractal_dimension_se", Role::Input, DataType::Decimal);
    schema.push("radius_worst", Role::Input, DataType::Decimal);
    schema.push("texture_worst", Role::Input, DataType::Decimal);
    schema.push("perimeter_worst", Role::Input, DataType::Decimal);
    schema.push("area_worst", Role::Input, DataType::Decimal);
    schema.push("smoothness_worst", Role::Input, DataType::Decimal);
    schema.push("compactness_worst", Role::Input, DataType::Decimal);
    schema.push("concavity_worst", Role::Input, DataType::Decimal);
    schema.push("concave points_worst", Role::Input, DataType::Decimal);
    schema.push("symmetry_worst", Role::Input, DataType::Decimal);
    schema.push("fractal_dimension_worst", Role::Input, DataType::Decimal);
    schema.push("diagnosis", Role::Output, DataType::Enum);
    schema
}

/// Loads the breast cancer data set from hugging face, with every 5th row held back for
/// validation.
pub(crate) async fn load_data() -> anyhow::Result<(DataSheet, DataSheet)> {
    let data_set = HGDataSet::new(
        "scikit-learn".into(),
        "breast-cancer-wisconsin".into(),
        Some(schema()),
        vec!["breast_cancer.csv".into()],
        HGValidationRules::Interval { interval: 5 }
    );
    hgface::load_data_set(data_set).await
}

/// Builds an untrained graph with a single 32 wide ReLU hidden layer.
pub(crate) fn design_model() -> anyhow::Result<DesignGraph> {
    let mut graph = DesignGraph::default();

    // inputs are combined in column index order, which sorts columns by name
    let columns = [
        "area_mean", "area_se", "area_worst",
        "compactness_mean", "compactness_se", "compactness_worst",
        "concave points_mean", "concave points_se", "concave points_worst",
        "concavity_mean", "concavity_se", "concavity_worst",
        "fractal_dimension_mean", "fractal_dimension_se", "fractal_dimension_worst",
        "perimeter_mean", "perimeter_se", "perimeter_worst",
        "radius_mean", "radius_se", "radius_worst",
        "smoothness_mean", "smoothness_se", "smoothness_worst",
        "symmetry_mean", "symmetry_se", "symmetry_worst",
        "texture_mean", "texture_se", "texture_worst"
    ];
    let mut inputs = Vec::with_capacity(columns.len());
    for column in columns {
        let input = graph.add(Input::new(column.to_string(), DataType::Decimal))?;
        inputs.push((input, Input::output()));
    }
    let combiner = graph.add(Combine::new(&inputs))?;

    // one hidden layer, then one score per diagnosis
    let hidden = graph.add(Weights::new(32, 1e-2, (combiner, Combine::output())))?;
    let relu = graph.add(ZeroNegative::new((hidden, Weights::output())))?;
    let scores = graph.add(Weights::new(2, 1e-2, (relu, ZeroNegative::output())))?;
    graph.add(Output::new("diagnosis".to_string(), DataType::Enum, (scores, Weights::output())))?;

    Ok(graph)
}
