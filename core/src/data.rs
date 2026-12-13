use std::collections::{LinkedList, hash_map::Iter};

use ahash::{AHashMap, HashMap};
use anyhow::Context;
use getset::Getters;
use serde::{Deserialize, Serialize};

/// All possible data types we can take as inputs or outputs to statistical models.
///
/// Variants:
/// * Decimal: A floating point number, stored as an `f32`.
/// * Integer: A whole number, stored as an `i32`.
/// * Enum: One option out of a fixed set of text options.
/// * ColorHex: An RGBA color, written as `#RRGGBB` or `#RRGGBBAA` hex text.
/// * Image: A grid of RGBA pixels, written as `WIDTHxHEIGHT:` followed by every pixel's hex
///   color, row by row.
/// * Text: Free text such as a review, split into word tokens when encoded.
#[derive(Default, Debug, Clone, Copy, Hash, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DataType {
    #[default]
    Decimal,
    Integer,
    Enum,
    ColorHex,
    Image,
    Text { vocab_size: usize, max_len: usize }
}

impl DataType {
    /// Converts some text into a stored value of this data type.
    ///
    /// Decimal and integer text is parsed into a number, enum and free text is stored as is,
    /// color text is parsed from hex, and image text is parsed from its size and pixel colors.
    ///
    /// # Parameters
    /// * str: The text to convert, such as one csv field.
    ///
    /// # Errors
    /// * The text is not a valid number for a decimal or integer data type.
    /// * The text is not a valid hex color for a color data type.
    /// * The text is not a valid `WIDTHxHEIGHT:` pixel list for an image data type.
    pub fn store(&self, str: String) -> anyhow::Result<DataStorage> {
        Ok(match self {
            Self::Decimal => DataStorage::Decimal(str.parse()?),
            Self::Integer => DataStorage::Integer(str.parse()?),
            Self::Enum => DataStorage::Enum(str),
            Self::ColorHex => parse_hex_color(&str)?,
            Self::Image => parse_image(&str)?,
            Self::Text { vocab_size: _, max_len: _ } => DataStorage::Text(str)
        })
    }

    /// Creates a converter that turns values of this data type into model weights, fitted to
    /// some sample data.
    ///
    /// Decimal and integer converters learn the mean and standard deviation of the sample, and
    /// enum converters learn the sorted, distinct options found in it.  Image converters learn the
    /// size every image shares.  Text converters learn the `DEFAULT_VOCAB_SIZE` most common
    /// tokens and cut or pad to `DEFAULT_MAX_LEN`; use `text_converter` to pick those settings.
    ///
    /// # Parameters
    /// * sample_data: Values of this data type to fit the converter to, usually every value of
    ///   one data sheet column.
    ///
    /// # Errors
    /// * `sample_data` is empty.
    /// * A value in `sample_data` is not stored as this data type.
    /// * Images in `sample_data` are not all the same size.
    pub fn input_converter(&self, sample_data: &[DataStorage]) -> anyhow::Result<DataConverter> {
        anyhow::ensure!(!sample_data.is_empty(), "no sample data to build an input converter from");

        match self {
            Self::Decimal => decimal_converter(sample_data),
            Self::Integer => integer_converter(sample_data),
            Self::Enum => enum_converter(sample_data),
            Self::ColorHex => color_converter(sample_data),
            Self::Image => image_converter(sample_data),
            Self::Text { vocab_size, max_len } => text_converter(sample_data, *vocab_size, *max_len)
        }
    }
}

/// A single value of one of the [`DataType`]s, as stored in a data sheet row.
///
/// Variants:
/// * Decimal: A floating point number.
/// * Integer: A whole number.
/// * Enum: The text of one enum option.
/// * ColorHex: An RGBA color, every channel from 0 to 1.
/// * Image: `width * height` RGBA pixels, row by row, every channel from 0 to 1.
/// * Text: The raw text, cleaned and split into tokens only when it is encoded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DataStorage {
    Decimal(f32),
    Integer(i32),
    Enum(String),
    ColorHex { r: f32, g: f32, b: f32, a: f32 },
    Image { pixels: Vec<[f32; 4]>, width: usize, height: usize },
    Text(String)
}

/// Converts values of one data sheet column to and from the `f32` weights a model works with.
/// Fitted to a column's sample values by `DataType::input_converter`.
///
/// Variants:
/// * Decimal: Normalizes a decimal to `(value − mean) / standard_deviation`, one weight.
/// * Integer: Normalizes an integer the same way as a decimal, one weight.
/// * Enum: One-hot encodes an option as one weight per entry of `options`, 1 for the matching
///   option and 0 for every other.
/// * ColorHex: Passes a color through as its four channels, red, green, blue, then alpha.
/// * Image: Passes every pixel of a `width` by `height` image through as its four channels,
///   pixel by pixel, row by row.  Takes `width * height * 4` weights.
/// * Text: Maps each token to its ID in `vocab`, `UNK_ID` if it is not there, keeps both ends
///   of texts longer than `max_len` tokens and pads shorter ones with `PAD_ID`, then appends a
///   mask of 1 for every real token and 0 for every pad.  Takes `2 * max_len` weights, the IDs
///   then the mask.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DataConverter {
    Decimal { mean: f32, standard_deviation: f32 },
    Integer { mean: f32, standard_deviation: f32 },
    Enum { options: Vec<String> },
    ColorHex,
    Image { width: usize, height: usize },
    Text { vocab: HashMap<String, u32>, max_len: usize }
}

impl DataConverter {
    /// The number of weights one value takes up once encoded: 1 for numeric converters, one per
    /// option for enum converters, 4 for color converters, 4 per pixel for image converters, and
    /// twice the max length for text converters.
    pub fn num_weights(&self) -> usize {
        match self {
            Self::Decimal { .. } => 1,
            Self::Integer { .. } => 1,
            Self::Enum { options } => options.len(),
            Self::ColorHex => 4,
            Self::Image { width, height } => width * height * 4,
            Self::Text { max_len, .. } => 2 * max_len
        }
    }

    /// Appends the model weights for one value to `out`.
    ///
    /// Numeric values are normalized with the converter's mean and standard deviation, enum
    /// values are one-hot encoded, colors and images pass their channels through, and text is
    /// written as token IDs followed by a padding mask.  `num_weights` weights are appended in
    /// total.
    ///
    /// # Parameters
    /// * value: The value to encode.
    /// * out: Buffer the weights are appended to.
    ///
    /// # Errors
    /// * `value` is not stored as the data type this converter was made for.
    /// * `value` is an enum option this converter does not know.
    /// * `value` is an image of a different size than this converter's.
    pub fn encode(&self, value: &DataStorage, out: &mut Vec<f32>) -> anyhow::Result<()> {
        match (self, value) {
            (Self::Decimal { mean, standard_deviation }, DataStorage::Decimal(v)) => {
                out.push((v - mean) / standard_deviation);
            },
            (Self::Integer { mean, standard_deviation }, DataStorage::Integer(v)) => {
                out.push((*v as f32 - mean) / standard_deviation);
            },
            (Self::Enum { options }, DataStorage::Enum(v)) => {
                let position = self.option_index(v)?;
                out.extend((0 .. options.len()).map(|i| if i == position { 1.0 } else { 0.0 }));
            },
            (Self::ColorHex, DataStorage::ColorHex { r, g, b, a }) => {
                out.extend([r, g, b, a]);
            },
            (Self::Image { width, height }, DataStorage::Image { pixels, width: w, height: h }) => {
                anyhow::ensure!(
                    (w, h) == (width, height),
                    "cannot encode a {w}x{h} image with a {width}x{height} image converter"
                );
                out.extend(pixels.iter().flatten());
            },
            (Self::Text { vocab, max_len }, DataStorage::Text(text)) => {
                let ids: Vec<u32> = tokenize(text)
                    .iter()
                    .map(|token| vocab.get(token).copied().unwrap_or(1))
                    .collect();

                // keep both ends when cutting, since a text's conclusion is often at its end
                let kept: Vec<u32> = if ids.len() > *max_len {
                    let head = max_len / 2;
                    ids[.. head]
                        .iter()
                        .chain(&ids[ids.len() - (max_len - head) ..])
                        .copied()
                        .collect()
                } else {
                    ids
                };

                // IDs then the mask, both padded out to the max length
                let real = kept.len();
                out.extend(kept.iter().map(|&id| id as f32));
                out.extend(std::iter::repeat_n(0 as f32, max_len - real));
                out.extend(std::iter::repeat_n(1.0, real));
                out.extend(std::iter::repeat_n(0.0, max_len - real));
            },
            _ => anyhow::bail!("cannot encode {value:?} with a {self:?} converter")
        }

        Ok(())
    }

    /// Reads the model weights of one value, as written by `encode`, back into a value.
    ///
    /// Enum weights give their highest scoring option, and numeric weights are scaled back to the
    /// column's units, with integers rounded to the nearest whole number.  Color and image
    /// channels are clamped from 0 to 1.
    ///
    /// # Parameters
    /// * encoded: The weights of one value, `num_weights` long.
    ///
    /// # Errors
    /// * `encoded` is not `num_weights` long.
    /// * An enum converter has no options to pick from.
    /// * This is a text converter, whose weights cannot be turned back into text.
    pub fn decode(&self, encoded: &[f32]) -> anyhow::Result<DataStorage> {
        anyhow::ensure!(
            encoded.len() == self.num_weights(),
            "{self:?} expects {} weights to decode but got {}", self.num_weights(), encoded.len()
        );

        match self {
            Self::Decimal { .. } => Ok(DataStorage::Decimal(self.denormalize(encoded[0])?)),
            Self::Integer { .. } => Ok(DataStorage::Integer(self.denormalize(encoded[0])?.round() as i32)),
            Self::Enum { options } => {
                let best = encoded
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .context("enum converter has no options to decode")?;
                Ok(DataStorage::Enum(options[best].clone()))
            },
            Self::ColorHex => Ok(DataStorage::ColorHex {
                r: encoded[0].clamp(0.0, 1.0),
                g: encoded[1].clamp(0.0, 1.0),
                b: encoded[2].clamp(0.0, 1.0),
                a: encoded[3].clamp(0.0, 1.0)
            }),
            Self::Image { width, height } => Ok(DataStorage::Image {
                pixels: encoded
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|pixel| pixel.map(|channel| channel.clamp(0.0, 1.0)))
                    .collect(),
                width: *width,
                height: *height
            }),
            Self::Text { .. } => anyhow::bail!("text cannot be decoded from model weights")
        }
    }

    /// Scales a normalized number from `encode` back to the column's units, without rounding.
    /// Color and image channels are not normalized, so they are given back unchanged.
    ///
    /// # Parameters
    /// * normalized: A weight as written by `encode` or predicted by a model.
    ///
    /// # Errors
    /// * This is an enum or text converter, which has no units to scale to.
    pub fn denormalize(&self, normalized: f32) -> anyhow::Result<f32> {
        match self {
            Self::Decimal { mean, standard_deviation } | Self::Integer { mean, standard_deviation } => {
                Ok(normalized * standard_deviation + mean)
            },
            Self::ColorHex | Self::Image { .. } => Ok(normalized),
            Self::Enum { .. } => anyhow::bail!("{self:?} is not a numeric converter"),
            Self::Text { .. } => anyhow::bail!("a text converter is not a numeric converter")
        }
    }

    /// Gives the position of an option in this enum converter's options, which is also the
    /// position of its 1 in the option's one-hot weights.
    ///
    /// # Parameters
    /// * option: The text of the option to find.
    ///
    /// # Errors
    /// * This is not an enum converter.
    /// * `option` is not one of this converter's options.
    pub fn option_index(&self, option: &str) -> anyhow::Result<usize> {
        let Self::Enum { options } = self else { anyhow::bail!("{self:?} is not an enum converter") };
        options
            .iter()
            .position(|o| o == option)
            .with_context(|| format!("{option:?} is not one of the known options {options:?}"))
    }
}

/// A table of rows that models are built, trained, and scored with, where every column has a
/// name, a [`DataType`], and a [`Role`] from the sheet's [`Schema`].
///
/// Columns are indexed by their names in sorted order, and every row is laid out in that order.
///
/// Fields:
/// * columns: The index of every column, keyed by column name.
/// * columns_rev: The name of every column, keyed by column index.
/// * schema: The data type and role of every column.
/// * data: Every row in the order they were added, each laid out in column index order.
#[derive(Default, Debug, Clone, Getters)]
pub struct DataSheet {
    #[getset(get = "pub")]
    columns: AHashMap<String, usize>,
    #[getset(get = "pub")]
    columns_rev: AHashMap<usize, String>,
    #[getset(get = "pub")]
    schema: Schema,
    data: LinkedList<Vec<DataStorage>>
}

impl DataSheet {

    /// Create a new empty `DataSheet`.
    pub fn new() -> Self { Self::default() }

    /// Gets the index of a column with a certain name, its position in every row.
    ///
    /// # Parameters
    /// * column: The name of the column.
    ///
    /// # Errors
    /// * The sheet has no column with that name.
    pub fn column_idx(&self, column: impl Into<String>) -> anyhow::Result<usize> {
        self.columns.get(&column.into()).copied().context("No column with that name")
    }

    /// Gets the name of the column at a position in every row.
    ///
    /// # Parameters
    /// * idx: The column index.
    ///
    /// # Errors
    /// * The sheet has no column at that index.
    pub fn column_name(&self, idx: usize) -> anyhow::Result<String> {
        self.columns_rev.get(&idx).cloned().context("No column with that index")
    }

    /// Creates an empty sheet with one column per schema entry, indexed in name order.
    ///
    /// # Parameters
    /// * schema: The name, data type, and role of every column.
    pub fn from_schema(schema: Schema) -> Self {
        let mut names = schema
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();
        names.sort();

        // index the columns both ways
        let columns = names
            .iter()
            .enumerate()
            .map(|(idx, name)| (name.clone(), idx))
            .collect();
        let columns_rev = names
            .into_iter()
            .enumerate()
            .collect();

        Self { columns, columns_rev, schema, data: LinkedList::new() }
    }

    /// Adds a row to the end of the sheet after checking it against the schema.
    ///
    /// # Parameters
    /// * data: The row's values, one per column in column index order.
    ///
    /// # Errors
    /// * The row does not have one value per column.
    /// * A value is not stored as its column's data type.
    pub fn push(&mut self, data: &[DataStorage]) -> anyhow::Result<()> {
        let types = self.column_types();
        anyhow::ensure!(
            data.len() == types.len(),
            "row has {} values but the schema has {} columns", data.len(), types.len()
        );

        // every value must match its column's type
        for (idx, (value, data_type)) in data.iter().zip(&types).enumerate() {
            anyhow::ensure!(
                storage_matches(*data_type, value),
                "column {} expects a {data_type:?} value but got {value:?}", self.column_name(idx)?
            );
        }

        self.data.push_back(data.to_vec());
        Ok(())
    }

    /// Moves every row of `other` onto the end of this sheet, keeping their order.  Both sheets
    /// must have matching schemas, which also means their columns share the same indices.
    pub fn merge(&mut self, mut other: DataSheet) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.schema.matches(&other.schema),
            "cannot merge data sheets with different schemas: {:?} and {:?}", self.schema, other.schema
        );
        self.data.append(&mut other.data);
        Ok(())
    }

    /// Splits this sheet into the rows `predicate` returns true for and the rows it returns false
    /// for, both keeping their order and this sheet's schema.  Rows are moved, not copied.
    pub fn partition<F>(self, mut predicate: F) -> (DataSheet, DataSheet)
    where
        F: FnMut(&[DataStorage]) -> bool
    {
        let mut matching = self.empty_clone();
        let mut rest = self.empty_clone();
        for row in self.data {
            if predicate(&row) { matching.data.push_back(row); } else { rest.data.push_back(row); }
        }
        (matching, rest)
    }

    /// Removes every row `predicate` returns true for, keeping the order of the rest.  Gives the
    /// number of rows removed.
    pub fn remove_all<F>(&mut self, mut predicate: F) -> usize
    where
        F: FnMut(&[DataStorage]) -> bool
    {
        let before = self.data.len();
        self.data = std::mem::take(&mut self.data)
            .into_iter()
            .filter(|row| !predicate(row))
            .collect();
        before - self.data.len()
    }

    /// An empty sheet with the same columns and schema as this one.
    fn empty_clone(&self) -> DataSheet {
        DataSheet {
            columns: self.columns.clone(),
            columns_rev: self.columns_rev.clone(),
            schema: self.schema.clone(),
            data: LinkedList::new()
        }
    }

    /// Iterates over every row in the order they were added, each laid out in column index order.
    pub fn iter(&self) -> impl Iterator<Item = &[DataStorage]> {
        self.data
            .iter()
            .map(|row| row.as_slice())
    }

    /// Parses csv text with a header row into a sheet using the given schema.
    ///
    /// Each schema column is read from the csv column with the same header, and any other csv
    /// columns are ignored.  Fields are trimmed of surrounding whitespace.
    ///
    /// # Parameters
    /// * schema: The name, data type, and role of every column to read.
    /// * csv_content: The csv text, starting with a header row.
    ///
    /// # Errors
    /// * The header row cannot be read.
    /// * The csv has no column for one of the schema's columns.
    /// * A row cannot be read or is missing a field.
    /// * A field is not a valid value of its column's data type.
    pub fn from_csv(schema: Schema, csv_content: &str) -> anyhow::Result<Self> {
        let mut sheet = Self::from_schema(schema);
        let types = sheet.column_types();
        let mut reader = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .flexible(true)
            .from_reader(csv_content.as_bytes());

        // find which csv field holds each schema column
        let headers = reader
            .headers()
            .context("failed to read csv header row")?
            .clone();
        let positions = (0 .. types.len())
            .map(|idx| {
                let name = sheet.column_name(idx)?;
                headers
                    .iter()
                    .position(|header| header == name)
                    .with_context(|| format!("csv has no column named {name}"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        // parse each record into a row in column index order
        for (row_idx, record) in reader.records().enumerate() {
            let record = record.with_context(|| format!("failed to read csv row {}", row_idx + 1))?;
            let row = positions
                .iter()
                .zip(&types)
                .enumerate()
                .map(|(idx, (&position, data_type))| {
                    let field = record
                        .get(position)
                        .with_context(|| format!("csv row {} is missing column {}", row_idx + 1, sheet.column_name(idx).unwrap_or_default()))?;
                    data_type
                        .store(field.to_string())
                        .with_context(|| format!("csv row {}: {field:?} is not a valid {data_type:?}", row_idx + 1))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            sheet.push(&row)?;
        }

        Ok(sheet)
    }

    /// Parses jsonl text, one json object per line, into a sheet using the given schema.  Each
    /// schema column is read from the object key with the same name, and other keys are ignored.
    /// Blank lines are skipped.
    pub fn from_jsonl(schema: Schema, jsonl_content: &str) -> anyhow::Result<Self> {
        let mut sheet = Self::from_schema(schema);
        let types = sheet.column_types();

        // parse each non-blank line into a row in column index order
        for (line_idx, line) in jsonl_content.lines().enumerate() {
            if line.trim().is_empty() { continue; }
            let object: serde_json::Map<String, serde_json::Value> = serde_json::from_str(line)
                .with_context(|| format!("jsonl line {} is not a json object", line_idx + 1))?;
            let row = types
                .iter()
                .enumerate()
                .map(|(idx, data_type)| {
                    let name = sheet.column_name(idx)?;
                    let field = match object.get(&name) {
                        Some(serde_json::Value::String(text)) => text.clone(),
                        Some(value) => value.to_string(),
                        None => anyhow::bail!("jsonl line {} is missing column {name}", line_idx + 1)
                    };
                    data_type
                        .store(field.clone())
                        .with_context(|| format!("jsonl line {}: {field:?} is not a valid {data_type:?}", line_idx + 1))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            sheet.push(&row)?;
        }

        Ok(sheet)
    }

    /// Reads the bytes of a parquet file into a sheet using the given schema.  Each schema column
    /// is read from the parquet column with the same name, and other columns are ignored.
    pub fn from_parquet(schema: Schema, bytes: Vec<u8>) -> anyhow::Result<Self> {
        let mut sheet = Self::from_schema(schema);
        let types = sheet.column_types();
        let reader = parquet::file::serialized_reader::SerializedFileReader::new(bytes::Bytes::from(bytes))
            .context("failed to open parquet file")?;

        // convert each record into a row in column index order
        let records = parquet::file::reader::FileReader::get_row_iter(&reader, None)
            .context("failed to read parquet rows")?;
        for (row_idx, record) in records.enumerate() {
            let record = record.with_context(|| format!("failed to read parquet row {}", row_idx + 1))?;
            let row = types
                .iter()
                .enumerate()
                .map(|(idx, data_type)| {
                    let name = sheet.column_name(idx)?;
                    let field = match record.get_column_iter().find(|(column, _)| **column == name) {
                        Some((_, parquet::record::Field::Str(text))) => text.clone(),
                        Some((_, value)) => value.to_string(),
                        None => anyhow::bail!("parquet has no column named {name}")
                    };
                    data_type
                        .store(field.clone())
                        .with_context(|| format!("parquet row {}: {field:?} is not a valid {data_type:?}", row_idx + 1))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            sheet.push(&row)?;
        }

         Ok(sheet)
    }

    /// Writes the sheet as csv text with a header row, columns in column index order.
    ///
    /// # Errors
    /// * A row cannot be written as csv.
    /// * The written csv is not valid UTF-8.
    pub fn to_csv(&self) -> anyhow::Result<String> {
        let mut writer = csv::Writer::from_writer(Vec::new());

        // header row followed by every data row
        let headers = (0 .. self.columns.len())
            .map(|idx| self.column_name(idx))
            .collect::<anyhow::Result<Vec<_>>>()?;
        writer.write_record(&headers)?;
        for row in self.iter() {
            writer.write_record(row.iter().map(storage_to_string))?;
        }

        let bytes = writer
            .into_inner()
            .context("failed to finish writing csv")?;
        Ok(String::from_utf8(bytes)?)
    }

    /// Schema types of every column, in column index order.
    fn column_types(&self) -> Vec<DataType> {
        let mut columns = self.schema
            .iter()
            .collect::<Vec<_>>();
        columns.sort_by(|a, b| a.0.cmp(b.0));
        columns
            .into_iter()
            .map(|(_, (data_type, _))| *data_type)
            .collect()
    }

    /// Builds a converter for every input column, fitted to the rows currently in the sheet.
    ///
    /// Decimal and integer columns learn their mean and standard deviation, and enum columns
    /// learn their options.  Columns are returned in column index order.
    ///
    /// # Errors
    /// * The sheet has no rows to fit the converters to.
    /// * A column is missing from the schema.
    pub fn build_input_schema(&self) -> anyhow::Result<Vec<(String, DataConverter)>> {
        self.build_role_schema(Role::Input)
    }

    /// Builds a converter for every output column, fitted to the rows currently in the sheet.
    ///
    /// Decimal and integer columns learn their mean and standard deviation, and enum columns
    /// learn their options.  Columns are returned in column index order.
    ///
    /// # Errors
    /// * The sheet has no rows to fit the converters to.
    /// * A column is missing from the schema.
    pub fn build_output_schema(&self) -> anyhow::Result<Vec<(String, DataConverter)>> {
        self.build_role_schema(Role::Output)
    }

    /// Fits a converter to every column with the given role, in column index order.
    fn build_role_schema(&self, role: Role) -> anyhow::Result<Vec<(String, DataConverter)>> {
        let mut converters = Vec::new();
        for idx in 0 .. self.columns.len() {
            let name = self.column_name(idx)?;
            let (data_type, column_role) = self.schema.0
                .get(&name)
                .with_context(|| format!("column {name} is not in the schema"))?;
            if *column_role != role { continue; }

            // fit the converter to every value in this column
            let values = self
                .iter()
                .map(|row| row[idx].clone())
                .collect::<Vec<_>>();
            let converter = data_type
                .input_converter(&values)
                .with_context(|| format!("failed to build a converter for column {name}"))?;
            converters.push((name, converter));
        }

        Ok(converters)
    }
}

/// The columns of a [`DataSheet`], each with a [`DataType`] and a [`Role`], keyed by column
/// name.
#[derive(Default, Debug, Clone)]
pub struct Schema(AHashMap<String, (DataType, Role)>);

/// What a model does with a data sheet column.
///
/// Variants:
/// * Input: The model reads the column to make its predictions.
/// * Output: The model predicts the column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Input,
    Output
}

impl Schema {
    /// Creates an empty schema with no columns.
    pub fn new() -> Self { Self::default() }

    /// Iterates over every column's name, data type, and role, in no particular order.
    pub fn iter<'a>(&'a self) -> Iter<'a, String, (DataType, Role)> {
        self.0.iter()
    }

    /// Adds a column to the schema, replacing any column with the same name.
    ///
    /// # Parameters
    /// * name: The column's name, matched against csv headers when reading csv.
    /// * role: Whether models read or predict the column.
    /// * data_type: The type of every value in the column.
    pub fn push(&mut self, name: impl Into<String>, role: Role, data_type: DataType) {
        self.0.insert(name.into(), (data_type, role));
    }

    /// Whether both schemas have the same columns, each with the same data type and role.  The
    /// order columns were pushed in does not matter.
    pub fn matches(&self, other: &Schema) -> bool {
        self.0 == other.0
    }
}

/// One named column of a [`DesignSchema`].
///
/// Fields:
/// * name: Name of the column, matched against csv headers.
/// * data_type: Type of every value in the column.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaEntry {
    pub name: String,
    pub data_type: DataType
}

/// The columns a model design reads and predicts, kept in the order they were listed.  Saved
/// with a design, and turned into a data sheet [`Schema`] with `to_schema`.
///
/// Fields:
/// * inputs: Columns the model reads to make its predictions.
/// * outputs: Columns the model predicts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesignSchema {
    pub inputs: Vec<SchemaEntry>,
    pub outputs: Vec<SchemaEntry>
}

impl DesignSchema {
    /// Converts this design schema into a data sheet [`Schema`], giving inputs the
    /// [`Role::Input`] role and outputs the [`Role::Output`] role.  A name used more than once
    /// keeps its last entry, outputs coming after inputs.
    pub fn to_schema(&self) -> Schema {
        let mut schema = Schema::new();
        for entry in &self.inputs {
            schema.push(entry.name.clone(), Role::Input, entry.data_type);
        }
        for entry in &self.outputs {
            schema.push(entry.name.clone(), Role::Output, entry.data_type);
        }
        schema
    }
}

/// Whether `value` is stored as the variant that `data_type` describes.
fn storage_matches(data_type: DataType, value: &DataStorage) -> bool {
    matches!(
        (data_type, value),
        (DataType::Decimal, DataStorage::Decimal(_))
            | (DataType::Integer, DataStorage::Integer(_))
            | (DataType::Enum, DataStorage::Enum(_))
            | (DataType::ColorHex, DataStorage::ColorHex { .. })
            | (DataType::Image, DataStorage::Image { .. })
            | (DataType::Text { .. }, DataStorage::Text(_))
    )
}

/// Text form of a stored value as it is written to csv.
fn storage_to_string(value: &DataStorage) -> String {
    match value {
        DataStorage::Decimal(v) => v.to_string(),
        DataStorage::Integer(v) => v.to_string(),
        DataStorage::Enum(v) | DataStorage::Text(v) => v.clone(),
        DataStorage::ColorHex { r, g, b, a } => color_to_hex(*r, *g, *b, *a),
        DataStorage::Image { pixels, width, height } => {
            let pixels: String = pixels
                .iter()
                .map(|[r, g, b, a]| color_to_hex(*r, *g, *b, *a))
                .collect();
            format!("{width}x{height}:{pixels}")
        }
    }
}

/// `#RRGGBB` hex text of a color, or `#RRGGBBAA` if it is not fully opaque.
fn color_to_hex(r: f32, g: f32, b: f32, a: f32) -> String {
    let [r, g, b, a] = [r, g, b, a].map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8);
    if a == 255 {
        format!("#{r:02x}{g:02x}{b:02x}")
    } else {
        format!("#{r:02x}{g:02x}{b:02x}{a:02x}")
    }
}

/// Parses `WIDTHxHEIGHT:` followed by `width * height` hex colors, row by row, into an image.
/// Each color is `#RRGGBB` or `#RRGGBBAA` and must start with `#`.
fn parse_image(text: &str) -> anyhow::Result<DataStorage> {
    let (size, pixels) = text
        .trim()
        .split_once(':')
        .with_context(|| format!("{text:?} has no WIDTHxHEIGHT: size before its pixels"))?;
    let (width, height) = size
        .split_once('x')
        .with_context(|| format!("{size:?} is not a WIDTHxHEIGHT image size"))?;
    let (width, height): (usize, usize) = (width.parse()?, height.parse()?);

    // every pixel is the text between two #s
    let pixels = pixels
        .split('#')
        .skip(1)
        .map(|hex| match parse_hex_color(hex)? {
            DataStorage::ColorHex { r, g, b, a } => Ok([r, g, b, a]),
            other => anyhow::bail!("{other:?} is not a color")
        })
        .collect::<anyhow::Result<Vec<[f32; 4]>>>()?;
    anyhow::ensure!(
        pixels.len() == width * height,
        "a {width}x{height} image needs {} pixels but got {}", width * height, pixels.len()
    );
    Ok(DataStorage::Image { pixels, width, height })
}

/// Parses `#RRGGBB` or `#RRGGBBAA` hex text, with or without the `#`, into a color.  Colors
/// without an alpha channel are fully opaque.
fn parse_hex_color(text: &str) -> anyhow::Result<DataStorage> {
    let digits = text
        .trim()
        .trim_start_matches('#');
    anyhow::ensure!(
        matches!(digits.len(), 6 | 8) && digits.is_ascii(),
        "{text:?} is not a #RRGGBB or #RRGGBBAA hex color"
    );

    // read each two digit channel as a fraction of 255
    let channel = |start: usize| -> anyhow::Result<f32> {
        let byte = u8::from_str_radix(&digits[start .. start + 2], 16)
            .with_context(|| format!("{text:?} is not a valid hex color"))?;
        Ok(byte as f32 / 255.0)
    };
    let a = if digits.len() == 8 { channel(6)? } else { 1.0 };
    Ok(DataStorage::ColorHex { r: channel(0)?, g: channel(2)?, b: channel(4)?, a })
}

/// Checks that every sample value is a color.  Color converters have nothing to fit.
fn color_converter(sample_data: &[DataStorage]) -> anyhow::Result<DataConverter> {
    if let Some(i) = sample_data
        .iter()
        .position(|value| !matches!(value, DataStorage::ColorHex { .. }))
    {
        anyhow::bail!("sample value {i} is not a color");
    }
    Ok(DataConverter::ColorHex)
}

/// Checks that every sample value is an image and that they all share the first one's size,
/// which the converter learns.
fn image_converter(sample_data: &[DataStorage]) -> anyhow::Result<DataConverter> {
    let mut size = None;
    for (i, value) in sample_data.iter().enumerate() {
        let DataStorage::Image { width, height, .. } = value else {
            anyhow::bail!("sample value {i} is not an image")
        };
        match size {
            None => size = Some((*width, *height)),
            Some((w, h)) => anyhow::ensure!(
                (w, h) == (*width, *height),
                "sample value {i} is {width}x{height} but earlier images are {w}x{h}"
            )
        }
    }
    let (width, height) = size.context("no sample images to learn a size from")?;
    Ok(DataConverter::Image { width, height })
}

/// Fits a text converter to the `vocab_size` most common tokens of the sample.
///
/// Tokens are split the same way `DataConverter::encode` splits them.  The most frequent token
/// gets ID 2, the next ID 3, and so on, after `PAD_ID` and `UNK_ID`.  Ties are broken
/// alphabetically so the same sample always gives the same IDs.  Fit this to the training split
/// only, so the vocabulary never sees test text.
///
/// # Parameters
/// * sample_data: Text values to count tokens in, usually every value of one data sheet column.
/// * vocab_size: The most tokens to keep, not counting `<pad>` and `<unk>`.
/// * max_len: The number of tokens every text is cut or padded to when encoded.
///
/// # Errors
/// * `max_len` is 0.
/// * A value in `sample_data` is not text.
pub fn text_converter(
    sample_data: &[DataStorage],
    vocab_size: usize,
    max_len: usize
) -> anyhow::Result<DataConverter> {
    anyhow::ensure!(max_len > 0, "a text converter needs a max length above 0");

    // count every token in the sample
    let mut counts: HashMap<String, usize> = HashMap::default();
    for (i, value) in sample_data.iter().enumerate() {
        let DataStorage::Text(text) = value else { anyhow::bail!("sample value {i} is not text") };
        for token in tokenize(text) {
            *counts.entry(token).or_default() += 1;
        }
    }

    // keep the most frequent tokens, numbered after <pad> and <unk>
    let mut ranked: Vec<(String, usize)> = counts
        .into_iter()
        .collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let vocab = ranked
        .into_iter()
        .take(vocab_size)
        .zip(2 ..)
        .map(|((token, _), id)| (token, id))
        .collect();

    Ok(DataConverter::Text { vocab, max_len })
}

/// Cleans text and splits it into lowercase word tokens.  HTML line breaks and punctuation are
/// dropped, apostrophes inside words are kept so "don't" stays one token, and stopwords are kept
/// since words like "not" carry the meaning in sentiment.
fn tokenize(text: &str) -> Vec<String> {
    text.replace("<br />", " ")
        .to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .map(|token| token.trim_matches('\''))
        .filter(|token| !token.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Fits a decimal converter to the mean and standard deviation of the sample.
fn decimal_converter(sample_data: &[DataStorage]) -> anyhow::Result<DataConverter> {
    let values = sample_data
        .iter()
        .enumerate()
        .map(|(i, value)| match value {
            DataStorage::Decimal(v) => Ok(*v),
            _ => anyhow::bail!("sample value {i} is not a decimal")
        })
        .collect::<anyhow::Result<Vec<f32>>>()?;

    let (mean, standard_deviation) = mean_and_deviation(&values);
    Ok(DataConverter::Decimal { mean, standard_deviation })
}

/// Fits an integer converter to the mean and standard deviation of the sample.
fn integer_converter(sample_data: &[DataStorage]) -> anyhow::Result<DataConverter> {
    let values = sample_data
        .iter()
        .enumerate()
        .map(|(i, value)| match value {
            DataStorage::Integer(v) => Ok(*v as f32),
            _ => anyhow::bail!("sample value {i} is not an integer")
        })
        .collect::<anyhow::Result<Vec<f32>>>()?;

    let (mean, standard_deviation) = mean_and_deviation(&values);
    Ok(DataConverter::Integer { mean, standard_deviation })
}

/// Collects the sorted, distinct options found in the sample.
fn enum_converter(sample_data: &[DataStorage]) -> anyhow::Result<DataConverter> {
    let mut options = sample_data
        .iter()
        .enumerate()
        .map(|(i, value)| match value {
            DataStorage::Enum(v) => Ok(v.clone()),
            _ => anyhow::bail!("sample value {i} is not an enum option")
        })
        .collect::<anyhow::Result<Vec<String>>>()?;

    options.sort();
    options.dedup();
    Ok(DataConverter::Enum { options })
}

/// Population mean and standard deviation of `values`, which must not be empty.  A column with no
/// spread gets a standard deviation of 1 so normalizing it never divides by zero.
fn mean_and_deviation(values: &[f32]) -> (f32, f32) {
    // population mean and variance
    let n = values.len() as f32;
    let mean = values.iter().sum::<f32>() / n;
    let variance = values
        .iter()
        .map(|v| (v - mean).powi(2))
        .sum::<f32>() / n;

    // a column with no spread keeps a standard deviation of 1
    let standard_deviation = variance.sqrt();
    if standard_deviation > 0.0 {
        (mean, standard_deviation)
    } else {
        (mean, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A schema with one decimal input and one enum output, pushed in the given order.
    fn schema(output_first: bool) -> Schema {
        let mut schema = Schema::new();
        if output_first {
            schema.push("label", Role::Output, DataType::Enum);
            schema.push("x", Role::Input, DataType::Decimal);
        } else {
            schema.push("x", Role::Input, DataType::Decimal);
            schema.push("label", Role::Output, DataType::Enum);
        }
        schema
    }

    #[test]
    fn matches_same_columns_in_any_order() {
        assert!(schema(false).matches(&schema(false)));
        assert!(schema(false).matches(&schema(true)));
        assert!(Schema::new().matches(&Schema::new()));
    }

    #[test]
    fn does_not_match_different_type() {
        let mut other = schema(false);
        other.push("x", Role::Input, DataType::Integer);
        assert!(!schema(false).matches(&other));
    }

    #[test]
    fn does_not_match_different_role() {
        let mut other = schema(false);
        other.push("x", Role::Output, DataType::Decimal);
        assert!(!schema(false).matches(&other));
    }

    #[test]
    fn does_not_match_extra_or_missing_column() {
        let mut extra = schema(false);
        extra.push("y", Role::Input, DataType::Decimal);
        assert!(!schema(false).matches(&extra));
        assert!(!extra.matches(&schema(false)));
    }

    #[test]
    fn does_not_match_renamed_column() {
        let mut renamed = Schema::new();
        renamed.push("z", Role::Input, DataType::Decimal);
        renamed.push("label", Role::Output, DataType::Enum);
        assert!(!schema(false).matches(&renamed));
    }

    /// The `x` value of every row of a sheet built from `schema`, in row order.
    fn x_values(sheet: &DataSheet) -> anyhow::Result<Vec<DataStorage>> {
        let x = sheet.column_idx("x")?;
        Ok(sheet
            .iter()
            .map(|row| row[x].clone())
            .collect())
    }

    #[test]
    fn from_jsonl_reads_rows_by_key() -> anyhow::Result<()> {
        let sheet = DataSheet::from_jsonl(schema(false), "{\"label\":\"a\",\"x\":1.5,\"extra\":true}\n\n{\"x\":2,\"label\":\"b\"}\n")?;
        assert_eq!(x_values(&sheet)?, vec![DataStorage::Decimal(1.5), DataStorage::Decimal(2.0)]);
        assert!(DataSheet::from_jsonl(schema(false), "{\"x\":1}\n").is_err());
        Ok(())
    }

    #[test]
    fn from_parquet_reads_rows_by_column() -> anyhow::Result<()> {
        use parquet::{
            data_type::{ByteArray, ByteArrayType, DoubleType},
            file::{properties::WriterProperties, writer::SerializedFileWriter},
            schema::parser::parse_message_type
        };

        // write a small parquet file with an extra column and swapped column order
        let path = std::env::temp_dir().join(format!("tutor_from_parquet_{}.parquet", uuid::Uuid::new_v4()));
        let parquet_schema = parse_message_type(
            "message test { required binary label (UTF8); required double x; required double extra; }"
        )?;
        let mut writer = SerializedFileWriter::new(
            std::fs::File::create(&path)?,
            parquet_schema.into(),
            WriterProperties::builder().build().into()
        )?;
        let mut group = writer.next_row_group()?;
        let mut label = group.next_column()?.context("missing label column")?;
        label.typed::<ByteArrayType>().write_batch(&[ByteArray::from("a"), ByteArray::from("b")], None, None)?;
        label.close()?;
        for values in [[1.5, 2.0], [9.0, 9.0]] {
            let mut column = group.next_column()?.context("missing double column")?;
            column.typed::<DoubleType>().write_batch(&values, None, None)?;
            column.close()?;
        }
        group.close()?;
        writer.close()?;

        let bytes = std::fs::read(&path);
        std::fs::remove_file(&path)?;
        let sheet = DataSheet::from_parquet(schema(false), bytes?);
        let sheet = sheet?;
        assert_eq!(x_values(&sheet)?, vec![DataStorage::Decimal(1.5), DataStorage::Decimal(2.0)]);
        let label = sheet.column_idx("label")?;
        assert_eq!(sheet.iter().next().map(|row| row[label].clone()), Some(DataStorage::Enum("a".into())));
        Ok(())
    }

    #[test]
    fn merge_appends_rows_in_order() -> anyhow::Result<()> {
        let mut first = DataSheet::from_csv(schema(false), "x,label\n1,a\n2,b\n")?;
        let second = DataSheet::from_csv(schema(true), "label,x\nc,3\n")?;
        first.merge(second)?;

        assert_eq!(
            x_values(&first)?,
            vec![DataStorage::Decimal(1.0), DataStorage::Decimal(2.0), DataStorage::Decimal(3.0)]
        );
        Ok(())
    }

    #[test]
    fn merge_into_empty_sheet() -> anyhow::Result<()> {
        let mut empty = DataSheet::from_schema(schema(false));
        empty.merge(DataSheet::from_csv(schema(false), "x,label\n1,a\n")?)?;
        assert_eq!(x_values(&empty)?, vec![DataStorage::Decimal(1.0)]);
        Ok(())
    }

    #[test]
    fn merge_rejects_different_schema_and_keeps_rows() -> anyhow::Result<()> {
        let mut first = DataSheet::from_csv(schema(false), "x,label\n1,a\n")?;
        let mut other_schema = schema(false);
        other_schema.push("x", Role::Input, DataType::Integer);
        let other = DataSheet::from_csv(other_schema, "x,label\n2,b\n")?;

        assert!(first.merge(other).is_err());
        assert_eq!(x_values(&first)?, vec![DataStorage::Decimal(1.0)]);
        Ok(())
    }

    /// Decimal values for `x_values` comparisons.
    fn decimals(values: &[f32]) -> Vec<DataStorage> {
        values
            .iter()
            .map(|v| DataStorage::Decimal(*v))
            .collect()
    }

    #[test]
    fn partition_splits_rows_in_order() -> anyhow::Result<()> {
        let sheet = DataSheet::from_csv(schema(false), "x,label\n1,a\n2,b\n3,a\n4,b\n")?;
        let label = sheet.column_idx("label")?;
        let (a, b) = sheet.partition(|row| row[label] == DataStorage::Enum("a".into()));

        assert_eq!(x_values(&a)?, decimals(&[1.0, 3.0]));
        assert_eq!(x_values(&b)?, decimals(&[2.0, 4.0]));
        Ok(())
    }

    #[test]
    fn partition_keeps_schema_on_both_sides() -> anyhow::Result<()> {
        let sheet = DataSheet::from_csv(schema(false), "x,label\n1,a\n")?;
        let (all, none) = sheet.partition(|_| true);

        assert!(all.schema().matches(&schema(false)));
        assert!(none.schema().matches(&schema(false)));
        assert_eq!(none.iter().count(), 0);

        // an empty side still takes rows laid out like the original
        let mut none = none;
        none.push(&[DataStorage::Enum("b".into()), DataStorage::Decimal(2.0)])?;
        Ok(())
    }

    #[test]
    fn partition_callback_can_count_rows() -> anyhow::Result<()> {
        let sheet = DataSheet::from_csv(schema(false), "x,label\n1,a\n2,a\n3,a\n4,a\n5,a\n6,a\n")?;
        let mut count = 0;
        let (validation, training) = sheet.partition(|_| {
            count += 1;
            count % 3 == 0
        });

        assert_eq!(x_values(&validation)?, decimals(&[3.0, 6.0]));
        assert_eq!(x_values(&training)?, decimals(&[1.0, 2.0, 4.0, 5.0]));
        Ok(())
    }

    #[test]
    fn partition_then_merge_round_trips() -> anyhow::Result<()> {
        let sheet = DataSheet::from_csv(schema(false), "x,label\n1,a\n2,b\n3,a\n")?;
        let (mut first, second) = sheet.partition(|row| row.contains(&DataStorage::Enum("a".into())));
        first.merge(second)?;
        assert_eq!(x_values(&first)?, decimals(&[1.0, 3.0, 2.0]));
        Ok(())
    }

    #[test]
    fn remove_all_drops_matching_rows_in_order() -> anyhow::Result<()> {
        let mut sheet = DataSheet::from_csv(schema(false), "x,label
1,a
2,?
3,b
4,?
")?;
        let missing = DataStorage::Enum("?".into());
        let removed = sheet.remove_all(|row| row.contains(&missing));

        assert_eq!(removed, 2);
        assert_eq!(x_values(&sheet)?, decimals(&[1.0, 3.0]));
        Ok(())
    }

    #[test]
    fn remove_all_with_no_matches_keeps_everything() -> anyhow::Result<()> {
        let mut sheet = DataSheet::from_csv(schema(false), "x,label
1,a
2,b
")?;
        assert_eq!(sheet.remove_all(|_| false), 0);
        assert_eq!(x_values(&sheet)?, decimals(&[1.0, 2.0]));

        assert_eq!(sheet.remove_all(|_| true), 2);
        assert_eq!(sheet.iter().count(), 0);
        Ok(())
    }

    #[test]
    fn parses_hex_colors() -> anyhow::Result<()> {
        let opaque = DataType::ColorHex.store("#ff0080".into())?;
        assert_eq!(opaque, DataStorage::ColorHex { r: 1.0, g: 0.0, b: 128.0 / 255.0, a: 1.0 });
        let translucent = DataType::ColorHex.store("00ff0000".into())?;
        assert_eq!(translucent, DataStorage::ColorHex { r: 0.0, g: 1.0, b: 0.0, a: 0.0 });

        assert!(DataType::ColorHex.store("#fff".into()).is_err());
        assert!(DataType::ColorHex.store("#gg0000".into()).is_err());
        assert!(DataType::ColorHex.store("#ffé0".into()).is_err());
        Ok(())
    }

    #[test]
    fn writes_hex_colors() -> anyhow::Result<()> {
        for text in ["#3b0918", "#3b091880"] {
            assert_eq!(storage_to_string(&DataType::ColorHex.store(text.into())?), text);
        }
        Ok(())
    }

    #[test]
    fn color_converter_round_trips() -> anyhow::Result<()> {
        let color = DataType::ColorHex.store("#3b091880".into())?;
        let converter = DataType::ColorHex.input_converter(std::slice::from_ref(&color))?;
        assert_eq!(converter.num_weights(), 4);

        let mut encoded = Vec::new();
        converter.encode(&color, &mut encoded)?;
        assert_eq!(converter.decode(&encoded)?, color);
        assert!(DataType::ColorHex.input_converter(&[DataStorage::Decimal(1.0)]).is_err());
        Ok(())
    }
}
