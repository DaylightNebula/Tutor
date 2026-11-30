use std::path::Path;

use sha2::{Digest, Sha256};
use tokio::{fs::File, io::{AsyncReadExt, BufReader}};

/// Take the sha256 file hash of a file at a given path
pub async fn sha256_local_file<P: AsRef<Path>>(path: P) -> anyhow::Result<String> {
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
