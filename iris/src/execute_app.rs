use std::collections::HashMap;

use anyhow::Context;
use eframe::egui::{self, Color32, color_picker};
use tutor_core::{
    data::{DataConverter, DataSheet, DataStorage, DataType, Role},
    graph::model::ModelGraph
};

/// Opens a window where the user fills in the model's input columns and presses a button to
/// see its predicted outputs.  Fields are built from `sheet`'s columns and start at its first row.
pub fn run(model: ModelGraph, sheet: &DataSheet) -> anyhow::Result<()> {
    let app = ExecuteApp::new(model, sheet)?;
    eframe::run_native(
        "iris graphs",
        eframe::NativeOptions::default(),
        Box::new(|_| Ok(Box::new(app)))
    ).map_err(|e| anyhow::anyhow!("failed to run the execute window: {e}"))
}

/// The execute window's state: the model, one editable field per input column, a full sheet row
/// whose output slots are placeholders, every column's name by index, and the last prediction or
/// error.
struct ExecuteApp {
    model: ModelGraph,
    fields: Vec<InputField>,
    template_row: Vec<DataStorage>,
    column_names: HashMap<usize, String>,
    result: Option<Result<Vec<(String, DataStorage)>, String>>
}

/// One input column the user can edit, at `index` in every sheet row.
struct InputField {
    index: usize,
    name: String,
    editor: FieldEditor
}

/// How an input column is edited: number text parsed as its data type, one of an enum
/// column's options, or a color.
#[derive(Debug, PartialEq)]
enum FieldEditor {
    Number { data_type: DataType, text: String },
    Choice { options: Vec<String>, selected: String },
    Color(Color32)
}

impl ExecuteApp {
    /// Builds the window state from the sheet's columns and first row.
    fn new(model: ModelGraph, sheet: &DataSheet) -> anyhow::Result<Self> {
        let template_row = sheet
            .iter()
            .next()
            .context("the data set has no rows to start the inputs from")?
            .to_vec();
        let fields = fields_from_sheet(sheet, &template_row)?;
        let column_names = sheet
            .columns_rev()
            .iter()
            .map(|(idx, name)| (*idx, name.clone()))
            .collect();

        Ok(Self { model, fields, template_row, column_names, result: None })
    }

    /// Runs the model on the current inputs, naming every predicted column.
    fn predict(&self) -> anyhow::Result<Vec<(String, DataStorage)>> {
        let row = build_row(&self.template_row, &self.fields)?;
        let inputs = row
            .into_iter()
            .enumerate()
            .map(|(idx, value)| {
                let name = self.column_names.get(&idx).cloned().unwrap_or_else(|| format!("column {idx}"));
                (name, value)
            })
            .collect();

        let mut outputs = Vec::new();
        for (id, value) in self.model.forward(&inputs)? {
            let name = self.model
                .get(id)
                .and_then(|node| node.as_output_node())
                .with_context(|| format!("output node {id} is not in the model"))?
                .output_name()
                .to_string();
            outputs.push((name, value));
        }
        outputs.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(outputs)
    }
}

impl eframe::App for ExecuteApp {
    /// Draws the inputs and predict button on the left and the outputs table on the right.
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let half_width = ui.available_width() / 2.0;
        egui::Panel::left("inputs_side")
            .resizable(true)
            .default_size(half_width)
            .show_inside(ui, |ui| {
                // predict button pinned to the bottom, inputs fill the rest
                egui::Panel::bottom("predict_bar").show_inside(ui, |ui| {
                    ui.add_space(6.0);
                    // a centered layout centers the text across the full-width button
                    let size = egui::vec2(ui.available_width(), 28.0);
                    if ui.add_sized(size, egui::Button::new("Predict")).clicked() {
                        self.result = Some(self.predict().map_err(|e| format!("{e:#}")));
                    }
                    ui.add_space(6.0);
                });
                egui::CentralPanel::default().show_inside(ui, |ui| self.show_inputs(ui));
            });
        egui::CentralPanel::default().show_inside(ui, |ui| self.show_outputs(ui));
    }
}

impl ExecuteApp {
    /// Draws one editor per input column.
    fn show_inputs(&mut self, ui: &mut egui::Ui) {
        ui.heading("Inputs");
        ui.separator();
        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("inputs").num_columns(2).striped(true).show(ui, |ui| {
                for field in &mut self.fields {
                    ui.label(&field.name);
                    match &mut field.editor {
                        FieldEditor::Number { text, .. } => {
                            ui.text_edit_singleline(text);
                        },
                        FieldEditor::Choice { options, selected } => {
                            egui::ComboBox::from_id_salt(field.index)
                                .selected_text(selected.as_str())
                                .show_ui(ui, |ui| {
                                    for option in options.iter() {
                                        ui.selectable_value(selected, option.clone(), option);
                                    }
                                });
                        },
                        FieldEditor::Color(color) => {
                            color_picker::color_edit_button_srgba(ui, color, color_picker::Alpha::OnlyBlend);
                        }
                    }
                    ui.end_row();
                }
            });
        });
    }

    /// Draws the last prediction as a column and prediction table, or why it failed.
    fn show_outputs(&self, ui: &mut egui::Ui) {
        ui.heading("Outputs");
        ui.separator();
        match &self.result {
            Some(Ok(outputs)) => {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    egui::Grid::new("outputs")
                        .num_columns(2)
                        .striped(true)
                        .min_col_width(120.0)
                        .spacing(egui::vec2(24.0, 6.0))
                        .show(ui, |ui| {
                            ui.strong("Column");
                            ui.strong("Prediction");
                            ui.end_row();

                            // one row per predicted column
                            for (name, value) in outputs {
                                ui.label(name);
                                ui.horizontal(|ui| {
                                    if let DataStorage::ColorHex { r, g, b, a } = value {
                                        color_picker::show_color(ui, to_color32(*r, *g, *b, *a), egui::vec2(24.0, 16.0));
                                    }
                                    ui.monospace(format_value(value));
                                });
                                ui.end_row();
                            }
                        });
                });
            },
            Some(Err(error)) => {
                ui.colored_label(Color32::RED, error);
            },
            None => {
                ui.weak("Press Predict to run the model.");
            }
        }
    }
}

/// Builds an editor for every input column, in column index order, starting at `defaults`.
fn fields_from_sheet(sheet: &DataSheet, defaults: &[DataStorage]) -> anyhow::Result<Vec<InputField>> {
    let types = sheet
        .schema()
        .iter()
        .map(|(name, (data_type, role))| (name.clone(), (*data_type, *role)))
        .collect::<HashMap<_, _>>();
    let enum_options = sheet
        .build_input_schema()?
        .into_iter()
        .filter_map(|(name, converter)| match converter {
            DataConverter::Enum { options } => Some((name, options)),
            _ => None
        })
        .collect::<HashMap<_, _>>();

    let mut fields = Vec::new();
    for index in 0 .. sheet.columns().len() {
        let name = sheet.column_name(index)?;
        let (data_type, role) = types
            .get(&name)
            .copied()
            .with_context(|| format!("column {name} is not in the schema"))?;
        if role != Role::Input { continue; }

        // start every editor at the default row's value
        let default = defaults
            .get(index)
            .with_context(|| format!("the default row has no value for column {name}"))?;
        let editor = match (data_type, default) {
            (DataType::Enum, DataStorage::Enum(selected)) => FieldEditor::Choice {
                options: enum_options.get(&name).cloned().unwrap_or_default(),
                selected: selected.clone()
            },
            (DataType::ColorHex, DataStorage::ColorHex { r, g, b, a }) => FieldEditor::Color(to_color32(*r, *g, *b, *a)),
            (DataType::Decimal | DataType::Integer, value) => FieldEditor::Number { data_type, text: format_value(value) },
            (_, value) => anyhow::bail!("column {name} is {data_type:?} but its default is {value:?}")
        };
        fields.push(InputField { index, name, editor });
    }

    Ok(fields)
}

/// Copies `template` and writes every field's parsed value into its column.
fn build_row(template: &[DataStorage], fields: &[InputField]) -> anyhow::Result<Vec<DataStorage>> {
    let mut row = template.to_vec();
    for field in fields {
        let value = match &field.editor {
            FieldEditor::Number { data_type, text } => data_type
                .store(text.trim().to_string())
                .with_context(|| format!("{} must be a {data_type:?}, got {text:?}", field.name))?,
            FieldEditor::Choice { selected, .. } => DataStorage::Enum(selected.clone()),
            FieldEditor::Color(color) => {
                let [r, g, b, a] = color
                    .to_srgba_unmultiplied()
                    .map(|channel| channel as f32 / 255.0);
                DataStorage::ColorHex { r, g, b, a }
            }
        };
        let slot = row
            .get_mut(field.index)
            .with_context(|| format!("the row has no column {} for {}", field.index, field.name))?;
        *slot = value;
    }
    Ok(row)
}

/// Converts color channels from 0 to 1 into an egui color.
fn to_color32(r: f32, g: f32, b: f32, a: f32) -> Color32 {
    let [r, g, b, a] = [r, g, b, a].map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8);
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

/// Text form of a value, with colors written as hex.
fn format_value(value: &DataStorage) -> String {
    match value {
        DataStorage::Decimal(v) => v.to_string(),
        DataStorage::Integer(v) => v.to_string(),
        DataStorage::Enum(v) => v.clone(),
        DataStorage::Text(v) => v.clone(),
        DataStorage::Image { pixels: _, width: _, height: _ } => "#todo".to_string(),
        DataStorage::ColorHex { r, g, b, a } => {
            let [r, g, b, a] = to_color32(*r, *g, *b, *a).to_srgba_unmultiplied();
            if a == 255 {
                format!("#{r:02x}{g:02x}{b:02x}")
            } else {
                format!("#{r:02x}{g:02x}{b:02x}{a:02x}")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use tutor_core::data::Schema;

    use super::*;

    /// A sheet with a decimal, enum, and color input and an enum output.  Columns are indexed by
    /// name: color 0, length 1, size 2, species 3.
    fn sample_sheet() -> anyhow::Result<DataSheet> {
        let mut schema = Schema::new();
        schema.push("length", Role::Input, DataType::Decimal);
        schema.push("size", Role::Input, DataType::Enum);
        schema.push("color", Role::Input, DataType::ColorHex);
        schema.push("species", Role::Output, DataType::Enum);

        let mut sheet = DataSheet::from_schema(schema);
        let red = DataStorage::ColorHex { r: 1.0, g: 0.0, b: 0.0, a: 1.0 };
        sheet.push(&[red.clone(), DataStorage::Decimal(1.5), DataStorage::Enum("small".into()), DataStorage::Enum("a".into())])?;
        sheet.push(&[red, DataStorage::Decimal(2.5), DataStorage::Enum("large".into()), DataStorage::Enum("b".into())])?;
        Ok(sheet)
    }

    fn first_row(sheet: &DataSheet) -> anyhow::Result<Vec<DataStorage>> {
        Ok(sheet.iter().next().context("no rows")?.to_vec())
    }

    #[test]
    fn fields_cover_only_inputs_with_defaults() -> anyhow::Result<()> {
        let sheet = sample_sheet()?;
        let fields = fields_from_sheet(&sheet, &first_row(&sheet)?)?;

        let names = fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>();
        assert_eq!(names, ["color", "length", "size"]);
        assert_eq!(fields[0].editor, FieldEditor::Color(Color32::RED));
        assert_eq!(fields[1].editor, FieldEditor::Number { data_type: DataType::Decimal, text: "1.5".into() });
        assert_eq!(
            fields[2].editor,
            FieldEditor::Choice { options: vec!["large".into(), "small".into()], selected: "small".into() }
        );
        Ok(())
    }

    #[test]
    fn build_row_writes_edits_into_their_columns() -> anyhow::Result<()> {
        let sheet = sample_sheet()?;
        let template = first_row(&sheet)?;
        let mut fields = fields_from_sheet(&sheet, &template)?;
        fields[0].editor = FieldEditor::Color(Color32::from_rgb(0, 0, 255));
        fields[1].editor = FieldEditor::Number { data_type: DataType::Decimal, text: " 4.25 ".into() };
        fields[2].editor = FieldEditor::Choice { options: vec![], selected: "large".into() };

        let row = build_row(&template, &fields)?;
        assert_eq!(row, [
            DataStorage::ColorHex { r: 0.0, g: 0.0, b: 1.0, a: 1.0 },
            DataStorage::Decimal(4.25),
            DataStorage::Enum("large".into()),
            DataStorage::Enum("a".into())
        ]);
        Ok(())
    }

    #[test]
    fn build_row_rejects_bad_numbers() -> anyhow::Result<()> {
        let sheet = sample_sheet()?;
        let template = first_row(&sheet)?;
        let mut fields = fields_from_sheet(&sheet, &template)?;
        fields[1].editor = FieldEditor::Number { data_type: DataType::Decimal, text: "abc".into() };

        let error = build_row(&template, &fields).expect_err("text is not a number");
        assert!(error.to_string().contains("length"), "{error}");
        Ok(())
    }

    #[test]
    fn format_value_writes_hex_colors() {
        assert_eq!(format_value(&DataStorage::ColorHex { r: 1.0, g: 0.5, b: 0.0, a: 1.0 }), "#ff8000");
        assert_eq!(format_value(&DataStorage::ColorHex { r: 0.0, g: 0.0, b: 0.0, a: 0.0 }), "#00000000");
        assert_eq!(format_value(&DataStorage::Integer(-3)), "-3");
    }
}
