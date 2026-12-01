use std::{collections::LinkedList, path::PathBuf};

use anyhow::Context;
use derive_more::Constructor;
use futures::StreamExt;
use getset::Getters;
use hf_hub::{HFClient, repository::RepoTreeEntry::self};

use crate::{data::{DataSheet, Schema}, utils::sha256_local_file};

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

/// Pulls the data set described via a `HGDataSet` instance from hugging face with
/// caching, then loads it and splits it as into its training and validation sets
/// based on its `validation_rules`.
///
/// CSV files are required to use the `schema` provided by `HGDataSet`, if one is
/// not provided, an error will occur.
///
/// # Supported File Types
/// * CSV
pub async fn load_data_set(data_set: HGDataSet) -> anyhow::Result<(DataSheet, DataSheet)> {
    let HGDataSet { owner, name, schema, files, validation_rules } = data_set;
    // let schema = schema.context("Schema is temporarily required until SQLite and other file format support is added.")?;

    // load all files
    let mut all_files = files.clone();
    match &validation_rules {
        HGValidationRules::Files { files: valid_files } => all_files.extend(valid_files.clone()),
        _ => {}
    }
    if all_files.iter().any(|path| {
        let ext = path.extension();
        if let Some(ext) = ext { !valid_data_set_file_ext(ext.to_string_lossy()) }
        else { true }
    }) {
        anyhow::bail!("Invalid files in HGDataSet");
    }

    // make sure every file of the data set is in the local cache
    pull_files(owner.clone(), name.clone())
        .await
        .with_context(|| format!("failed to pull data set"))?;

    // get root path to cache
    let cache_root_path: PathBuf = format!(
        "./hf_cache/datasets/{}/{}/",
        owner.clone(),
        name.clone()
    ).into();

    // setup training and validation data sheets
    let mut training = Option::<DataSheet>::None;
    let mut validation = Option::<DataSheet>::None;

    // load all training paths
    for in_cache_path in files.iter() {
        load_data_sheet(&mut training, schema.as_ref(), &cache_root_path, in_cache_path).await?;
    }

    // handle validation rules
    match &validation_rules {
        // load all cache paths in the given list of validation files to the validation data sheet
        HGValidationRules::Files { files: valid_files } => {
            for in_cache_path in valid_files.iter() {
                load_data_sheet(&mut validation, schema.as_ref(), &cache_root_path, in_cache_path).await?;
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
pub async fn load_data_sheet(root_sheet: &mut Option<DataSheet>, schema: Option<&Schema>, cache_root_path: &PathBuf, in_cache_path: &PathBuf) -> anyhow::Result<()> {
    let mut path = cache_root_path.clone();
    path.push(in_cache_path);

    let ext: &str = &path.extension()
        .context("Missing extension")?
        .to_string_lossy();

    let sheet = match ext {
        "csv" => DataSheet::from_csv(
            schema.context("CSV requires schema be provided")?.clone(),
            &tokio::fs::read_to_string(path).await?
        )?,
        "jsonl" => DataSheet::from_jsonl(
            schema.context("JSONL requires schema be provided")?.clone(),
            &tokio::fs::read_to_string(path).await?
        )?,
        "parquet" => DataSheet::from_parquet(
            schema.context("Parquet temporarily requires schema be provided")?.clone(),
            &tokio::fs::read_to_string(path).await?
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

pub fn valid_data_set_file_ext(ext: impl Into<String>) -> bool {
    let ext: &str = &ext.into().to_lowercase();
    match ext {
        "csv" => true,
        "jsonl" => true,
        "parquet" => true,
        _ => false
    }
}

/// Download all files for a dataset given its hugging face owner account name and the dataset name
pub async fn pull_files(
    owner: impl Into<String>,
    name: impl Into<String>
) -> anyhow::Result<Vec<PathBuf>> {
    // pull dataset owner and name, then establish the root file for the dataset
    let owner = owner.into();
    let name = name.into();
    let cache_root_path: PathBuf = format!(
        "./hf_cache/datasets/{}/{}/",
        owner.clone(),
        name.clone()
    ).into();

    // create a new client, pull a dataset reference
    let client = HFClient::new()?;
    let dataset = client.dataset(owner, name);

    // pull a list of files in the data set and pin it
    let file_list_stream = dataset.list_tree()
        .recursive(true)
        .send()?;
    futures::pin_mut!(file_list_stream);

    // loop through all entries in the file list, mark files for redownload if hash mismatch or missing
    let mut to_download = LinkedList::<(String, PathBuf)>::new();
    while let Some(entry) = file_list_stream.next().await {
        match entry? {
            RepoTreeEntry::File { path, size, lfs, .. } => {
                let mut cache_path = cache_root_path.clone();
                cache_path.push(&path);
                let mut download = !std::fs::exists(cache_path.clone())?;

                if !download {
                    let metadata = std::fs::metadata(cache_path.clone())?;
                    let fs_size = metadata.len();

                    if fs_size != size {
                        println!("File size mismatch for {path}...");
                        download = true;
                    }

                    if !download && let Some(lfs) = lfs {
                        if let Some(hash) = lfs.sha256 {
                            println!("Verifying hash of {}...", path);

                            let fs_hash = sha256_local_file(cache_path.clone()).await?;
                            if hash != fs_hash {
                                println!("HASH MISMATCH {} {}", hash, fs_hash);
                                download = true;
                            }
                        }
                    }
                }

                if download {
                    to_download.push_back((path, cache_path));
                }
            },
            RepoTreeEntry::Directory { .. } => {}
        }
    }

    let mut final_paths = Vec::with_capacity(to_download.len());
    for (hg_path, cache_path) in to_download.into_iter() {
        println!("Downloading {}...", hg_path);

        // download into the cache root, the hub keeps the file's path inside the repo
        let _download = dataset.download_file()
            .filename(&hg_path)
            .local_dir(&cache_root_path)
            .send()
            .await?;

        final_paths.push(cache_path.clone());
        println!("Downloaded file to {:?}", cache_path);
    }

    Ok(final_paths)
}
