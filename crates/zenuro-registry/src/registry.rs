use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("model '{name}' version {version} not found")]
    NotFound { name: String, version: u32 },

    #[error("could not acquire registry lock within timeout")]
    LockTimeout,

    #[error(
        "checkpoint integrity mismatch for '{name}' v{version}: expected {expected}, got {actual}"
    )]
    IntegrityMismatch {
        name: String,
        version: u32,
        expected: String,
        actual: String,
    },
}

pub type RegistryResult<T> = std::result::Result<T, RegistryError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelStage {
    Development,
    Staging,
    Production,
    Archived,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelLineage {
    pub dataset_name: String,
    pub dataset_fingerprint: String,
    pub run_id: String,
    pub code_version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelVersion {
    pub model_name: String,
    pub version: u32,
    pub checkpoint_path: String,
    pub checkpoint_sha256: Option<String>,
    pub stage: ModelStage,
    pub lineage: ModelLineage,
    pub metadata: serde_json::Value,
    pub registered_unix_secs: u64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct RegistryStore {
    models: BTreeMap<String, Vec<ModelVersion>>,
}

struct LockGuard {
    path: PathBuf,
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[derive(Debug, Clone)]
pub struct ModelRegistry {
    dir: PathBuf,
    index_path: PathBuf,
}

impl ModelRegistry {
    pub fn open(root: impl Into<PathBuf>) -> RegistryResult<Self> {
        let dir = root.into();
        fs::create_dir_all(&dir)?;
        let index_path = dir.join("registry.json");
        let reg = Self { dir, index_path };
        let _lock = reg.acquire_lock()?;
        if !reg.index_path.exists() {
            reg.write_store_atomic(&RegistryStore::default())?;
        }
        Ok(reg)
    }

    pub fn register(
        &self,
        model_name: impl Into<String>,
        checkpoint_path: impl Into<String>,
        lineage: ModelLineage,
        metadata: serde_json::Value,
    ) -> RegistryResult<ModelVersion> {
        let _lock = self.acquire_lock()?;
        let name = model_name.into();
        let ckpt_str = checkpoint_path.into();
        let checkpoint_sha256 = compute_checkpoint_sha256(Path::new(&ckpt_str))?;

        let mut store = self.read_store()?;
        let versions = store.models.entry(name.clone()).or_default();
        let next_ver = versions.last().map_or(1, |m| m.version + 1);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let entry = ModelVersion {
            model_name: name,
            version: next_ver,
            checkpoint_path: ckpt_str,
            checkpoint_sha256,
            stage: ModelStage::Development,
            lineage,
            metadata,
            registered_unix_secs: ts,
        };
        versions.push(entry.clone());
        self.write_store_atomic(&store)?;
        Ok(entry)
    }

    pub fn promote(
        &self,
        model_name: &str,
        version: u32,
        stage: ModelStage,
    ) -> RegistryResult<ModelVersion> {
        let _lock = self.acquire_lock()?;
        let mut store = self.read_store()?;
        let versions = store
            .models
            .get_mut(model_name)
            .ok_or_else(|| RegistryError::NotFound {
                name: model_name.to_string(),
                version,
            })?;
        let target = versions
            .iter_mut()
            .find(|m| m.version == version)
            .ok_or_else(|| RegistryError::NotFound {
                name: model_name.to_string(),
                version,
            })?;
        target.stage = stage;
        let updated = target.clone();
        self.write_store_atomic(&store)?;
        Ok(updated)
    }

    pub fn verify_checkpoint(&self, model_name: &str, version: u32) -> RegistryResult<()> {
        let entry = self.get(model_name, version)?;
        if let Some(expected) = entry.checkpoint_sha256 {
            let actual =
                compute_checkpoint_sha256(Path::new(&entry.checkpoint_path))?.unwrap_or_default();
            if actual != expected {
                return Err(RegistryError::IntegrityMismatch {
                    name: model_name.to_string(),
                    version,
                    expected,
                    actual,
                });
            }
        }
        Ok(())
    }

    pub fn get(&self, model_name: &str, version: u32) -> RegistryResult<ModelVersion> {
        let store = self.read_store()?;
        store
            .models
            .get(model_name)
            .and_then(|v| v.iter().find(|m| m.version == version).cloned())
            .ok_or_else(|| RegistryError::NotFound {
                name: model_name.to_string(),
                version,
            })
    }

    pub fn latest_in_stage(
        &self,
        model_name: &str,
        stage: ModelStage,
    ) -> RegistryResult<Option<ModelVersion>> {
        let store = self.read_store()?;
        Ok(store
            .models
            .get(model_name)
            .and_then(|v| v.iter().rev().find(|m| m.stage == stage).cloned()))
    }

    pub fn list(&self, model_name: &str) -> RegistryResult<Vec<ModelVersion>> {
        let store = self.read_store()?;
        Ok(store.models.get(model_name).cloned().unwrap_or_default())
    }

    fn acquire_lock(&self) -> RegistryResult<LockGuard> {
        let lock_path = self.dir.join("registry.lock");
        for _ in 0..100 {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(_) => return Ok(LockGuard { path: lock_path }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(RegistryError::Io(e)),
            }
        }
        Err(RegistryError::LockTimeout)
    }

    fn read_store(&self) -> RegistryResult<RegistryStore> {
        let bytes = fs::read(&self.index_path)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    fn write_store_atomic(&self, store: &RegistryStore) -> RegistryResult<()> {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.dir.join(format!("registry.json.tmp.{seq}"));
        let json = serde_json::to_vec_pretty(store)?;
        fs::write(&tmp_path, json)?;
        fs::rename(&tmp_path, &self.index_path)?;
        Ok(())
    }
}

pub fn compute_checkpoint_sha256(path: &Path) -> RegistryResult<Option<String>> {
    let target = if path.is_dir() {
        path.join("model.safetensors")
    } else {
        path.to_path_buf()
    };
    if !target.exists() {
        return Ok(None);
    }
    let bytes = fs::read(target)?;
    Ok(Some(sha256_hex(&bytes)))
}

pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().copied().enumerate() {
            w[i] = u32::from_be_bytes(word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        let next = [a, b, c, d, e, f, g, hh];
        for (slot, val) in h.iter_mut().zip(next) {
            *slot = slot.wrapping_add(val);
        }
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{word:08x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_versioning_lineage_promotion_and_sha256_integrity() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let dir = std::env::temp_dir().join("zenuro_registry_unit_test_v2");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ckpt_file = dir.join("model.safetensors");
        fs::write(&ckpt_file, b"valid-weights-v1").unwrap();

        let reg = ModelRegistry::open(&dir).unwrap();
        let v1 = reg
            .register(
                "xor_classifier",
                ckpt_file.to_string_lossy().into_owned(),
                ModelLineage {
                    dataset_name: "xor".into(),
                    dataset_fingerprint: "abc123".into(),
                    run_id: "run-1".into(),
                    code_version: "0.1.0".into(),
                },
                serde_json::json!({ "accuracy": 1.0 }),
            )
            .unwrap();
        assert_eq!(v1.version, 1);
        assert!(v1.checkpoint_sha256.is_some());
        reg.verify_checkpoint("xor_classifier", 1).unwrap();

        fs::write(&ckpt_file, b"tampered-weights").unwrap();
        let err = reg.verify_checkpoint("xor_classifier", 1).unwrap_err();
        assert!(matches!(err, RegistryError::IntegrityMismatch { .. }));

        reg.promote("xor_classifier", 1, ModelStage::Staging)
            .unwrap();
        reg.promote("xor_classifier", 1, ModelStage::Production)
            .unwrap();

        let prod = reg
            .latest_in_stage("xor_classifier", ModelStage::Production)
            .unwrap()
            .unwrap();
        assert_eq!(prod.version, 1);
        assert_eq!(prod.lineage.run_id, "run-1");

        let _ = fs::remove_dir_all(&dir);
    }
}
