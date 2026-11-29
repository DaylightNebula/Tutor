use std::{collections::LinkedList, path::{Path, PathBuf}};

use anyhow::Context;
use futures::StreamExt;
use hf_hub::{HFClient, repository::RepoTreeEntry::self};
use sha2::{Digest, Sha256};
use tokio::{fs::File, io::{AsyncReadExt, BufReader}};

#[allow(dead_code)] // will be used, hiding warnings until used
async fn pull_files(
    owner: impl Into<String>,
    name: impl Into<String>
) -> anyhow::Result<()> {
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

                            let fs_hash = sha256_file(cache_path.clone()).await?;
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
            RepoTreeEntry::Directory { .. } => println!("Directory")
        }
    }

    for (hg_path, cache_path) in to_download.into_iter() {
        println!("Downloading {}...", hg_path);

        let _download = dataset.download_file()
            .filename(&hg_path)
            .local_dir(cache_path.parent().context("Cache path lost parent")?)
            .send()
            .await?;

        println!("Downloaded file to {:?}", cache_path);
    }

    Ok(())
}

async fn sha256_file<P: AsRef<Path>>(path: P) -> anyhow::Result<String> {
    let file = File::open(path).await?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();

    // stream the file in chunks into the hasher
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    // finalize and format as a lowercase hex string
    let hash = hasher.finalize();
    Ok(hash.iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use crate::hgface::pull_files;

    #[tokio::test]
    async fn download_cache_iris() -> anyhow::Result<()> {
        pull_files("scikit-learn", "iris").await
    }
}
