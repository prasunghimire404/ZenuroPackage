use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use zenuro_core::{DType, Device};
use zenuro_nn::Module;
use zenuro_tensor::Tensor;
use thiserror::Error;

pub const CHECKPOINT_FORMAT_VERSION: u32 = 1;
pub const MAX_CHECKPOINT_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("safetensors error: {0}")]
    Safetensors(String),

    #[error(
        "incompatible checkpoint format version {found} (supported: {CHECKPOINT_FORMAT_VERSION})"
    )]
    UnsupportedVersion { found: u32 },

    #[error("checkpoint validation failed: {0}")]
    Validation(String),

    #[error("shape mismatch for parameter '{name}': expected {expected:?}, got {got:?}")]
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },

    #[error("dtype mismatch for parameter '{name}': expected {expected}, got {got}")]
    DTypeMismatch {
        name: String,
        expected: String,
        got: String,
    },

    #[error("checkpoint limit exceeded ({limit}): max {max}, actual {actual}")]
    LimitExceeded {
        limit: &'static str,
        max: usize,
        actual: usize,
    },

    #[error("zenuro error: {0}")]
    Core(#[from] zenuro_core::Error),
}

pub type IoResult<T> = std::result::Result<T, IoError>;

impl From<IoError> for zenuro_core::Error {
    fn from(err: IoError) -> Self {
        match err {
            IoError::ShapeMismatch { expected, got, .. } => {
                zenuro_core::Error::ShapeMismatch { expected, got }
            }
            other => zenuro_core::Error::InvalidConfig(other.to_string()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    pub format_version: u32,
    pub zenuro_version: String,
    pub architecture: String,
    pub seed: u64,
    pub config: serde_json::Value,
    pub params: Vec<ParamSpec>,
}

impl CheckpointMetadata {
    pub fn new(architecture: impl Into<String>, seed: u64, config: serde_json::Value) -> Self {
        Self {
            format_version: CHECKPOINT_FORMAT_VERSION,
            zenuro_version: env!("CARGO_PKG_VERSION").to_string(),
            architecture: architecture.into(),
            seed,
            config,
            params: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoadedCheckpoint {
    pub metadata: CheckpointMetadata,
    pub tensors: BTreeMap<String, Tensor>,
}

type ParamBuffer = (String, Vec<usize>, Vec<u8>);

fn collect_param_buffers(module: &dyn Module) -> IoResult<(Vec<ParamBuffer>, Vec<ParamSpec>)> {
    let vars = module.parameters();
    let mut buffers = Vec::with_capacity(vars.len());
    let mut specs = Vec::with_capacity(vars.len());
    for (idx, var) in vars.iter().enumerate() {
        let name = format!("param.{idx}");
        let t = var.data();
        let shape = t.shape().to_vec();
        let mut raw = Vec::with_capacity(t.numel() * 8);
        for &v in t.as_slice() {
            if !v.is_finite() {
                return Err(IoError::Validation(format!(
                    "parameter '{name}' contains non-finite value"
                )));
            }
            raw.extend_from_slice(&v.to_le_bytes());
        }
        specs.push(ParamSpec {
            name: name.clone(),
            shape: shape.clone(),
            dtype: DType::F64,
        });
        buffers.push((name, shape, raw));
    }
    Ok((buffers, specs))
}

pub fn serialize_checkpoint_bytes(
    module: &dyn Module,
    meta: &CheckpointMetadata,
) -> IoResult<Vec<u8>> {
    let (buffers, specs) = collect_param_buffers(module)?;
    let mut full_meta = meta.clone();
    full_meta.format_version = CHECKPOINT_FORMAT_VERSION;
    full_meta.params = specs;

    let meta_json = serde_json::to_string(&full_meta)?;
    let mut st_meta = HashMap::new();
    st_meta.insert("zenuro_checkpoint".to_string(), meta_json);

    let views: Vec<(&str, TensorView<'_>)> = buffers
        .iter()
        .map(|(name, shape, raw)| {
            TensorView::new(StDtype::F64, shape.clone(), raw.as_slice())
                .map(|view| (name.as_str(), view))
                .map_err(|e| IoError::Safetensors(e.to_string()))
        })
        .collect::<IoResult<Vec<_>>>()?;

    safetensors::serialize(views, &Some(st_meta)).map_err(|e| IoError::Safetensors(e.to_string()))
}

pub fn save_checkpoint<P: AsRef<Path>>(
    path: P,
    module: &dyn Module,
    meta: &CheckpointMetadata,
) -> IoResult<()> {
    let bytes = serialize_checkpoint_bytes(module, meta)?;
    if let Some(parent) = path.as_ref().parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, bytes)?;
    Ok(())
}

pub fn load_checkpoint_bytes(bytes: &[u8]) -> IoResult<LoadedCheckpoint> {
    if bytes.len() > MAX_CHECKPOINT_BYTES {
        return Err(IoError::LimitExceeded {
            limit: "max_checkpoint_bytes",
            max: MAX_CHECKPOINT_BYTES,
            actual: bytes.len(),
        });
    }
    if bytes.len() < 8 {
        return Err(IoError::Validation(
            "checkpoint shorter than 8-byte safetensors header length".into(),
        ));
    }
    let header_len_u64 = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let header_len = usize::try_from(header_len_u64).map_err(|_| IoError::LimitExceeded {
        limit: "max_header_bytes",
        max: MAX_HEADER_BYTES,
        actual: usize::MAX,
    })?;
    if header_len > MAX_HEADER_BYTES {
        return Err(IoError::LimitExceeded {
            limit: "max_header_bytes",
            max: MAX_HEADER_BYTES,
            actual: header_len,
        });
    }
    if 8usize.saturating_add(header_len) > bytes.len() {
        return Err(IoError::Validation(
            "safetensors header length exceeds file size".into(),
        ));
    }

    let (_hdr_size, st_meta) =
        SafeTensors::read_metadata(bytes).map_err(|e| IoError::Safetensors(e.to_string()))?;
    let meta_map = st_meta.metadata().as_ref().ok_or_else(|| {
        IoError::Validation("missing checkpoint metadata in safetensors header".into())
    })?;
    let meta_json = meta_map
        .get("zenuro_checkpoint")
        .ok_or_else(|| IoError::Validation("missing 'zenuro_checkpoint' metadata key".into()))?;
    let meta: CheckpointMetadata = serde_json::from_str(meta_json)?;
    if meta.format_version != CHECKPOINT_FORMAT_VERSION {
        return Err(IoError::UnsupportedVersion {
            found: meta.format_version,
        });
    }

    let st = SafeTensors::deserialize(bytes).map_err(|e| IoError::Safetensors(e.to_string()))?;
    let mut tensors = BTreeMap::new();

    for spec in &meta.params {
        let view = st.tensor(&spec.name).map_err(|_| {
            IoError::Validation(format!(
                "missing tensor '{}' declared in metadata",
                spec.name
            ))
        })?;
        if view.shape() != spec.shape.as_slice() {
            return Err(IoError::ShapeMismatch {
                name: spec.name.clone(),
                expected: spec.shape.clone(),
                got: view.shape().to_vec(),
            });
        }
        let values = decode_view_f64(&spec.name, spec.dtype, &view)?;
        let tensor = Tensor::from_vec(values, &spec.shape)?;
        tensors.insert(spec.name.clone(), tensor);
    }

    Ok(LoadedCheckpoint {
        metadata: meta,
        tensors,
    })
}

pub fn load_checkpoint_file<P: AsRef<Path>>(path: P) -> IoResult<LoadedCheckpoint> {
    let meta_fs = fs::metadata(path.as_ref())?;
    let len = usize::try_from(meta_fs.len()).unwrap_or(usize::MAX);
    if len > MAX_CHECKPOINT_BYTES {
        return Err(IoError::LimitExceeded {
            limit: "max_checkpoint_bytes",
            max: MAX_CHECKPOINT_BYTES,
            actual: len,
        });
    }
    let bytes = fs::read(path)?;
    load_checkpoint_bytes(&bytes)
}

pub fn load_module_from_checkpoint<P: AsRef<Path>>(
    path: P,
    module: &mut dyn Module,
    device: Device,
) -> IoResult<CheckpointMetadata> {
    let loaded = load_checkpoint_file(path)?;
    let vars = module.parameters();
    if vars.len() != loaded.metadata.params.len() {
        return Err(IoError::Validation(format!(
            "parameter count mismatch: model expects {}, checkpoint has {}",
            vars.len(),
            loaded.metadata.params.len()
        )));
    }
    for (idx, var) in vars.iter().enumerate() {
        let name = format!("param.{idx}");
        let tensor = loaded.tensors.get(&name).ok_or_else(|| {
            IoError::Validation(format!("missing parameter '{name}' in checkpoint"))
        })?;
        if tensor.shape() != var.shape().as_slice() {
            return Err(IoError::ShapeMismatch {
                name,
                expected: var.shape(),
                got: tensor.shape().to_vec(),
            });
        }
        var.set_data(tensor.clone().on(device)?)?;
    }
    Ok(loaded.metadata)
}

pub fn save_bundle<P: AsRef<Path>>(
    dir: P,
    module: &dyn Module,
    meta: &CheckpointMetadata,
) -> IoResult<()> {
    let dir_ref = dir.as_ref();
    fs::create_dir_all(dir_ref)?;
    let weights_path = dir_ref.join("model.safetensors");
    let config_path = dir_ref.join("config.json");
    save_checkpoint(&weights_path, module, meta)?;
    let loaded = load_checkpoint_file(&weights_path)?;
    let cfg_bytes = serde_json::to_vec_pretty(&loaded.metadata)?;
    fs::write(config_path, cfg_bytes)?;
    Ok(())
}

pub fn load_bundle<P: AsRef<Path>>(
    dir: P,
    module: &mut dyn Module,
    device: Device,
) -> IoResult<CheckpointMetadata> {
    let dir_ref = dir.as_ref();
    let config_bytes = fs::read(dir_ref.join("config.json"))?;
    let cfg_meta: CheckpointMetadata = serde_json::from_slice(&config_bytes)?;
    if cfg_meta.format_version != CHECKPOINT_FORMAT_VERSION {
        return Err(IoError::UnsupportedVersion {
            found: cfg_meta.format_version,
        });
    }
    let loaded_meta =
        load_module_from_checkpoint(dir_ref.join("model.safetensors"), module, device)?;
    if cfg_meta.architecture != loaded_meta.architecture || cfg_meta.params != loaded_meta.params {
        return Err(IoError::Validation(
            "config.json metadata does not match model.safetensors header".into(),
        ));
    }
    Ok(loaded_meta)
}

fn decode_view_f64(name: &str, expected: DType, view: &TensorView<'_>) -> IoResult<Vec<f64>> {
    match (expected, view.dtype()) {
        (DType::F64, StDtype::F64) => {
            let vals: Vec<f64> = view
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(f64::from_le_bytes)
                .collect();
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(IoError::Validation(format!(
                    "parameter '{name}' contains non-finite f64 values"
                )));
            }
            Ok(vals)
        }
        (DType::F32, StDtype::F32) => {
            let vals: Vec<f64> = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(|b| f64::from(f32::from_le_bytes(b)))
                .collect();
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(IoError::Validation(format!(
                    "parameter '{name}' contains non-finite f32 values"
                )));
            }
            Ok(vals)
        }
        (_, actual) => Err(IoError::DTypeMismatch {
            name: name.to_string(),
            expected: expected.to_string(),
            got: format!("{actual:?}"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_nn::{Linear, Sequential, Tanh};

    #[test]
    fn checkpoint_roundtrip_and_malformed_rejection() {
        let mut model = Sequential::new()
            .add(Linear::with_seed(2, 4, 10).unwrap())
            .add(Tanh)
            .add(Linear::with_seed(4, 1, 11).unwrap());
        model.to(Device::Cpu).unwrap();
        let meta = CheckpointMetadata::new(
            "xor_mlp",
            42,
            serde_json::json!({ "layers": [2, 4, 1], "act": "tanh" }),
        );

        let dir = std::env::temp_dir().join("zenuro_io_roundtrip_test");
        let _ = fs::remove_dir_all(&dir);
        save_bundle(&dir, &model, &meta).unwrap();

        let mut restored = Sequential::new()
            .add(Linear::with_seed(2, 4, 999).unwrap())
            .add(Tanh)
            .add(Linear::with_seed(4, 1, 998).unwrap());
        let loaded_meta = load_bundle(&dir, &mut restored, Device::Cpu).unwrap();
        assert_eq!(loaded_meta.architecture, "xor_mlp");
        assert_eq!(loaded_meta.seed, 42);

        let x = zenuro_autograd::Var::from_tensor(
            Tensor::from_slice(&[0.0, 1.0, 1.0, 0.0], &[2, 2])
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
        );
        let y_orig = model.forward(&x).unwrap();
        let y_rest = restored.forward(&x).unwrap();
        assert_eq!(y_orig.data().as_slice(), y_rest.data().as_slice());

        // Reject wrong target shapes
        let mut bad_shape_model = Sequential::new().add(Linear::with_seed(3, 4, 1).unwrap());
        let err = load_module_from_checkpoint(
            dir.join("model.safetensors"),
            &mut bad_shape_model,
            Device::Cpu,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            IoError::Validation(_) | IoError::ShapeMismatch { .. }
        ));

        // Reject oversized header length without reading payload
        let mut header_bomb = Vec::new();
        header_bomb.extend_from_slice(&((MAX_HEADER_BYTES + 1) as u64).to_le_bytes());
        header_bomb.extend_from_slice(b"{}");
        let bomb_err = load_checkpoint_bytes(&header_bomb).unwrap_err();
        assert!(matches!(bomb_err, IoError::LimitExceeded { .. }));

        // Reject truncated/corrupt bytes
        assert!(load_checkpoint_bytes(&[1, 2, 3]).is_err());

        // Reject unsupported checkpoint version
        let ckpt_bytes = serialize_checkpoint_bytes(&model, &meta).unwrap();
        let hdr_len = u64::from_le_bytes(ckpt_bytes[0..8].try_into().unwrap()) as usize;
        let bad_hdr_str = std::str::from_utf8(&ckpt_bytes[8..8 + hdr_len])
            .unwrap()
            .replace("\\\"format_version\\\":1", "\\\"format_version\\\":99");
        let mut bad_ckpt = Vec::new();
        bad_ckpt.extend_from_slice(&(bad_hdr_str.len() as u64).to_le_bytes());
        bad_ckpt.extend_from_slice(bad_hdr_str.as_bytes());
        bad_ckpt.extend_from_slice(&ckpt_bytes[8 + hdr_len..]);
        let ver_err = load_checkpoint_bytes(&bad_ckpt).unwrap_err();
        assert!(matches!(ver_err, IoError::UnsupportedVersion { found: 99 }));
        let _ = fs::remove_dir_all(&dir);
    }
}
