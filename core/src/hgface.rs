use std::path::{Path, PathBuf};

use anyhow::Context;
use derive_more::Constructor;
use futures::StreamExt;
use getset::Getters;
use hf_hub::{HFClient, repository::RepoTreeEntry::self};
use nebfs::{CachedFile, File, LocalFileBackend};

use crate::data::{DataSheet, Schema};

/// Represents a hugging face dataset, what files are in the data set, and how the
/// validation set should be determined from the data set.  A schema may be provided
/// and if it is provided all data loaded must match that schema.
#[derive(Constructor, Getters, Clone, Debug)]
pub struct HGDataSet {
    #[getset(get = "pub")]
    owner: String,
    #[getset(get = "pub")]
    name: String,
    #[getset(get = "pub")]
    schema: Option<Schema>,
    #[getset(get = "pub")]
    files: Vec<PathBuf>,
    #[getset(get = "pub")]
    validation_rules: HGValidationRules
}

/// Determines how a `HGDataSet` determines what entries in the data set should
/// be in the validation set vs the training set.
#[derive(Clone, Debug)]
pub enum HGValidationRules {
    Files { files: Vec<PathBuf> },
    Interval { interval: usize }
}

/// Loads the files of a `HGDataSet`, which are pulled into their cache on first read, then
/// splits them into training and validation sets based on its `validation_rules`.
///
/// Every file type currently requires the `schema` provided by `HGDataSet`.
///
/// # Supported File Types
/// * CSV
/// * JSONL
/// * Parquet
pub async fn load_data_set(data_set: HGDataSet) -> anyhow::Result<(DataSheet, DataSheet)> {
    let HGDataSet { owner, name, schema, files, validation_rules } = data_set;

    // make sure every training and validation file has a supported extension
    let mut all_files = files.clone();
    if let HGValidationRules::Files { files: valid_files } = &validation_rules {
        all_files.extend(valid_files.clone());
    }
    for path in all_files.iter() {
        let ext = path
            .extension()
            .with_context(|| format!("Missing extension on {path:?}"))?;
        if !valid_data_set_file_ext(ext.to_string_lossy()) {
            anyhow::bail!("Invalid file in HGDataSet: {path:?}");
        }
    }

    // setup training and validation data sheets
    let mut training = Option::<DataSheet>::None;
    let mut validation = Option::<DataSheet>::None;

    // load all training files, each is pulled into the cache on first read
    for path in files.iter() {
        let file = resolve_file(&owner, &name, path);
        load_data_sheet(&mut training, schema.as_ref(), &file).await?;
    }

    // handle validation rules
    match &validation_rules {
        // load all files in the given list of validation files to the validation data sheet
        HGValidationRules::Files { files: valid_files } => {
            for path in valid_files.iter() {
                let file = resolve_file(&owner, &name, path);
                load_data_sheet(&mut validation, schema.as_ref(), &file).await?;
            }
        },

        // split the data sheet by a certain interval (interval of 5 would mean 80% go to training + 20% to validation)
        HGValidationRules::Interval { interval } => {
            let parent_sheet = training.context("Training set not initialzied")?;
            let mut idx = 0;
            let split = parent_sheet.partition(|_row| {
                idx += 1;
                idx % interval != 0
            });
            training = Some(split.0);
            validation = Some(split.1);
        }
    }

    Ok((
        training.context("Training set not initialized")?,
        validation.context("Validation set not initialized")?
    ))
}

/// Load a data sheet from a cache path
pub async fn load_data_sheet(root_sheet: &mut Option<DataSheet>, schema: Option<&Schema>, file: &CachedFile) -> anyhow::Result<()> {
    let ext = file_extension(file)?;
    let sheet = match ext.as_str() {
        "csv" => DataSheet::from_csv(
            schema.context("CSV requires schema be provided")?.clone(),
            &file.read_string(None).await?
        )?,
        "jsonl" => DataSheet::from_jsonl(
            schema.context("JSONL requires schema be provided")?.clone(),
            &file.read_string(None).await?
        )?,
        "parquet" => DataSheet::from_parquet(
            schema.context("Parquet temporarily requires schema be provided")?.clone(),
            file.read(None).await?
        )?,
        _ => anyhow::bail!("Unsupport file type: {ext:?}")
    };

    if let Some(root_sheet) = root_sheet {
        root_sheet.merge(sheet)?;
    } else {
        *root_sheet = Some(sheet);
    }

    Ok(())
}

/// Gets the lowercase extension of a cached file from the last element of its parent path.
fn file_extension(file: &CachedFile) -> anyhow::Result<String> {
    let ext = LocalFileBackend::new()?
        .resolve_path(file.parent_file())
        .extension()
        .with_context(|| format!("Missing extension on {:?}", file.parent_file()))?
        .to_string_lossy()
        .to_lowercase();
    Ok(ext)
}

/// Builds the `CachedFile` for a file in a hugging face dataset, given the file's path inside the
/// dataset repo.  The file is read from hugging face over `https` and cached under `./hf_cache`.
pub fn resolve_file(owner: &str, name: &str, path: impl AsRef<Path>) -> CachedFile {
    // join the path with forward slashes so windows paths still form a valid url
    let path = path
        .as_ref()
        .components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/");

    let url = format!("https://huggingface.co/datasets/{owner}/{name}/resolve/main/{path}");
    CachedFile::new("local://./hf_cache".into(), url.as_str().into())
}

pub fn valid_data_set_file_ext(ext: impl Into<String>) -> bool {
    let ext: &str = &ext.into().to_lowercase();
    match ext {
        "csv" => true,
        "jsonl" => true,
        "parquet" => true,
        _ => false
    }
}

pub async fn pull_files(
    owner: impl Into<String>,
    name: impl Into<String>
) -> anyhow::Result<Vec<CachedFile>> {
    let owner = owner.into();
    let name = name.into();

    // create a new client, pull a dataset reference
    let client = HFClient::new()?;
    let dataset = client.dataset(&owner, &name);

    // pull a list of files in the data set and pin it
    let file_list_stream = dataset
        .list_tree()
        .recursive(true)
        .send()?;
    futures::pin_mut!(file_list_stream);

    // wrap every file in the data set in a cached file pointing at its hugging face url
    let mut files = Vec::new();
    while let Some(entry) = file_list_stream.next().await {
        if let RepoTreeEntry::File { path, .. } = entry? {
            files.push(resolve_file(&owner, &name, path));
        }
    }

    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_file_builds_url_and_cache_path() -> anyhow::Result<()> {
        let file = resolve_file("stanfordnlp", "imdb", PathBuf::from("plain_text").join("train.parquet"));
        let backend = LocalFileBackend::new()?;

        // the parent file points at the hugging face url, split into path elements
        assert_eq!(file.parent_file().backend(), "https");
        let parent = backend.resolve_path(file.parent_file());
        assert!(parent.ends_with("huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/train.parquet"));

        // the cached copy lives under ./hf_cache on the local backend
        let cached = file.resolve_cached();
        assert_eq!(cached.backend(), "local");
        let cached_path = backend.resolve_path(&cached);
        assert!(cached_path.starts_with(std::env::current_dir()?.join("hf_cache")));
        assert!(cached_path.ends_with("plain_text/train.parquet"));
        assert_eq!(file_extension(&file)?, "parquet");
        Ok(())
    }
}
