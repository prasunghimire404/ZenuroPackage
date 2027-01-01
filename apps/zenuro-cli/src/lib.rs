use serde::{Deserialize, Serialize};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use zenuro::prelude::*;
use zenuro_infer::{encode_onnx_mlp, Predictor};
use zenuro_io::{
    load_checkpoint_file, load_module_from_checkpoint, save_bundle, CheckpointMetadata,
};
use zenuro_registry::{ModelLineage, ModelRegistry, ModelStage, ModelVersion};
use zenuro_serve::{serve_with_shutdown, AppState, ServeConfig};
use zenuro_track::FileTracker;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MlpConfig {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub output_dim: usize,
    pub epochs: usize,
    pub lr: f64,
    pub seed: u64,
    pub model_name: String,
    pub checkpoint_dir: String,
    pub tracker_dir: Option<String>,
    pub registry_dir: Option<String>,
    pub features: Vec<Vec<f64>>,
    pub targets: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TrainReport {
    pub run_id: Option<String>,
    pub model_version: Option<u32>,
    pub final_loss: f64,
    pub checkpoint_dir: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EvalReport {
    pub samples: usize,
    pub mse: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PredictOutput {
    pub predictions: Vec<Vec<f64>>,
}

fn resolve_weights_file(checkpoint_path: &Path) -> PathBuf {
    if checkpoint_path.is_dir() {
        checkpoint_path.join("model.safetensors")
    } else {
        checkpoint_path.to_path_buf()
    }
}

fn build_mlp(
    input_dim: usize,
    hidden_dim: usize,
    output_dim: usize,
    seed: u64,
) -> Result<Sequential> {
    let mut model = Sequential::new()
        .add(Linear::with_seed(input_dim, hidden_dim, seed)?)
        .add(Tanh)
        .add(Linear::with_seed(hidden_dim, output_dim, seed + 1)?)
        .add(Sigmoid);
    model.to(Device::Cpu)?;
    Ok(model)
}

fn read_mlp_dims(meta: &CheckpointMetadata) -> Result<(usize, usize, usize)> {
    let cfg = &meta.config;
    let input_dim = cfg["input_dim"]
        .as_u64()
        .ok_or_else(|| Error::InvalidConfig("checkpoint config missing input_dim".into()))?
        as usize;
    let hidden_dim = cfg["hidden_dim"]
        .as_u64()
        .ok_or_else(|| Error::InvalidConfig("checkpoint config missing hidden_dim".into()))?
        as usize;
    let output_dim = cfg["output_dim"]
        .as_u64()
        .ok_or_else(|| Error::InvalidConfig("checkpoint config missing output_dim".into()))?
        as usize;
    Ok((input_dim, hidden_dim, output_dim))
}

fn pack_xy(cfg: &MlpConfig) -> Result<(Tensor, Tensor)> {
    let n = cfg.features.len();
    if n == 0 || cfg.targets.len() != n {
        return Err(Error::InvalidConfig(
            "features and targets must be non-empty and equal length".into(),
        ));
    }
    let mut x_flat = Vec::with_capacity(n * cfg.input_dim);
    let mut y_flat = Vec::with_capacity(n * cfg.output_dim);
    for (r, row) in cfg.features.iter().enumerate() {
        if row.len() != cfg.input_dim || cfg.targets[r].len() != cfg.output_dim {
            return Err(Error::ShapeMismatch {
                expected: vec![cfg.input_dim, cfg.output_dim],
                got: vec![row.len(), cfg.targets[r].len()],
            });
        }
        x_flat.extend_from_slice(row);
        y_flat.extend_from_slice(&cfg.targets[r]);
    }
    let x = Tensor::from_vec(x_flat, &[n, cfg.input_dim])?;
    let y = Tensor::from_vec(y_flat, &[n, cfg.output_dim])?;
    Ok((x, y))
}

pub fn run_train(config_path: &Path) -> Result<TrainReport> {
    let cfg_bytes = fs::read(config_path).map_err(|e| Error::InvalidConfig(e.to_string()))?;
    let cfg: MlpConfig =
        serde_json::from_slice(&cfg_bytes).map_err(|e| Error::InvalidConfig(e.to_string()))?;
    let (x, y) = pack_xy(&cfg)?;

    let mut model = build_mlp(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, cfg.seed)?;
    let history = Trainer::adam(&mut model, cfg.lr, Loss::Mse)
        .epochs(cfg.epochs)
        .seed(cfg.seed)
        .fit(&x, &y)?;
    let final_loss = history.train_losses.last().copied().unwrap_or(0.0);

    let run_id = if let Some(track_dir) = &cfg.tracker_dir {
        let tracker =
            FileTracker::new(track_dir).map_err(|e| Error::InvalidConfig(e.to_string()))?;
        let run = tracker
            .start_run(
                &cfg.model_name,
                cfg.seed,
                serde_json::to_value(&cfg).unwrap_or(serde_json::Value::Null),
            )
            .map_err(|e| Error::InvalidConfig(e.to_string()))?;
        for (ep, &loss_val) in history.train_losses.iter().enumerate() {
            tracker
                .log_metric(&run.run_id, ep + 1, ep + 1, "loss", loss_val)
                .map_err(|e| Error::InvalidConfig(e.to_string()))?;
        }
        Some(run.run_id)
    } else {
        None
    };

    let meta = CheckpointMetadata::new(
        "mlp",
        cfg.seed,
        serde_json::json!({
            "input_dim": cfg.input_dim,
            "hidden_dim": cfg.hidden_dim,
            "output_dim": cfg.output_dim,
        }),
    );
    save_bundle(&cfg.checkpoint_dir, &model, &meta).map_err(Error::from)?;

    let model_version = if let Some(reg_dir) = &cfg.registry_dir {
        let reg = ModelRegistry::open(reg_dir).map_err(|e| Error::InvalidConfig(e.to_string()))?;
        let ver = reg
            .register(
                &cfg.model_name,
                &cfg.checkpoint_dir,
                ModelLineage {
                    dataset_name: cfg.model_name.clone(),
                    dataset_fingerprint: format!("rows:{}", cfg.features.len()),
                    run_id: run_id.clone().unwrap_or_else(|| "manual".into()),
                    code_version: env!("CARGO_PKG_VERSION").to_string(),
                },
                serde_json::json!({ "final_loss": final_loss }),
            )
            .map_err(|e| Error::InvalidConfig(e.to_string()))?;
        Some(ver.version)
    } else {
        None
    };

    Ok(TrainReport {
        run_id,
        model_version,
        final_loss,
        checkpoint_dir: cfg.checkpoint_dir,
    })
}

pub fn run_eval(config_path: &Path, checkpoint_path: &Path) -> Result<EvalReport> {
    let cfg_bytes = fs::read(config_path).map_err(|e| Error::InvalidConfig(e.to_string()))?;
    let cfg: MlpConfig =
        serde_json::from_slice(&cfg_bytes).map_err(|e| Error::InvalidConfig(e.to_string()))?;
    let (x, y) = pack_xy(&cfg)?;

    let weights_file = resolve_weights_file(checkpoint_path);
    let model = build_mlp(cfg.input_dim, cfg.hidden_dim, cfg.output_dim, cfg.seed)?;
    let predictor =
        Predictor::from_checkpoint(weights_file, model, Device::Cpu).map_err(Error::from)?;
    let preds = predictor.predict(&x)?;
    let mse_val = zenuro::metrics::mse(preds.as_slice(), y.as_slice())?;
    Ok(EvalReport {
        samples: cfg.features.len(),
        mse: mse_val,
    })
}

pub fn run_predict(checkpoint_path: &Path, input_path: &Path) -> Result<PredictOutput> {
    let weights_file = resolve_weights_file(checkpoint_path);
    let loaded = load_checkpoint_file(&weights_file).map_err(Error::from)?;
    let (input_dim, hidden_dim, output_dim) = read_mlp_dims(&loaded.metadata)?;

    let raw = fs::read(input_path).map_err(|e| Error::InvalidConfig(e.to_string()))?;
    let rows: Vec<Vec<f64>> =
        serde_json::from_slice(&raw).map_err(|e| Error::InvalidConfig(e.to_string()))?;
    if rows.is_empty() {
        return Err(Error::EmptyTensor);
    }
    let mut flat = Vec::with_capacity(rows.len() * input_dim);
    for r in &rows {
        if r.len() != input_dim {
            return Err(Error::ShapeMismatch {
                expected: vec![input_dim],
                got: vec![r.len()],
            });
        }
        flat.extend_from_slice(r);
    }
    let x = Tensor::from_vec(flat, &[rows.len(), input_dim])?;
    let model = build_mlp(input_dim, hidden_dim, output_dim, loaded.metadata.seed)?;
    let predictor =
        Predictor::from_checkpoint(weights_file, model, Device::Cpu).map_err(Error::from)?;
    let preds = predictor.predict(&x)?;
    let out_slice = preds.as_slice();
    let predictions = out_slice
        .chunks_exact(output_dim)
        .map(<[f64]>::to_vec)
        .collect();
    Ok(PredictOutput { predictions })
}

pub fn run_register(
    registry_dir: &Path,
    model_name: &str,
    checkpoint_path: &Path,
    promote: Option<&str>,
) -> Result<ModelVersion> {
    let reg = ModelRegistry::open(registry_dir).map_err(|e| Error::InvalidConfig(e.to_string()))?;
    let ver = reg
        .register(
            model_name,
            checkpoint_path.to_string_lossy().into_owned(),
            ModelLineage {
                dataset_name: model_name.to_string(),
                dataset_fingerprint: "cli".into(),
                run_id: "cli".into(),
                code_version: env!("CARGO_PKG_VERSION").to_string(),
            },
            serde_json::json!({}),
        )
        .map_err(|e| Error::InvalidConfig(e.to_string()))?;
    if let Some(stage_str) = promote {
        let stage = match stage_str.to_ascii_lowercase().as_str() {
            "staging" => ModelStage::Staging,
            "production" => ModelStage::Production,
            "archived" => ModelStage::Archived,
            _ => {
                return Err(Error::InvalidConfig(format!(
                    "unknown promotion stage '{stage_str}'"
                )));
            }
        };
        return reg
            .promote(model_name, ver.version, stage)
            .map_err(|e| Error::InvalidConfig(e.to_string()));
    }
    Ok(ver)
}

pub fn run_export_onnx(checkpoint_path: &Path, output_path: &Path) -> Result<usize> {
    let weights_file = resolve_weights_file(checkpoint_path);
    let loaded = load_checkpoint_file(&weights_file).map_err(Error::from)?;
    let (input_dim, hidden_dim, output_dim) = read_mlp_dims(&loaded.metadata)?;
    let mut model = build_mlp(input_dim, hidden_dim, output_dim, loaded.metadata.seed)?;
    load_module_from_checkpoint(&weights_file, &mut model, Device::Cpu).map_err(Error::from)?;
    let params = model.parameters();
    if params.len() < 4 {
        return Err(Error::InvalidConfig(
            "expected 4 parameter tensors for 2-layer MLP export".into(),
        ));
    }
    let w1 = params[0].data().t()?;
    let b1 = params[1].data();
    let w2 = params[2].data().t()?;
    let b2 = params[3].data();
    let bytes = encode_onnx_mlp(
        &[
            ("l1", &w1, &b1, Some("Tanh")),
            ("l2", &w2, &b2, Some("Sigmoid")),
        ],
        "input",
        "output",
    );
    fs::write(output_path, &bytes).map_err(|e| Error::InvalidConfig(e.to_string()))?;
    Ok(bytes.len())
}

pub fn run_serve(checkpoint_path: &Path, addr_str: &str, api_key: Option<String>) -> Result<()> {
    let addr: SocketAddr = addr_str
        .parse()
        .map_err(|e| Error::InvalidConfig(format!("invalid socket addr '{addr_str}': {e}")))?;
    let weights_file = resolve_weights_file(checkpoint_path);
    let loaded = load_checkpoint_file(&weights_file).map_err(Error::from)?;
    let (input_dim, hidden_dim, output_dim) = read_mlp_dims(&loaded.metadata)?;
    let model = build_mlp(input_dim, hidden_dim, output_dim, loaded.metadata.seed)?;
    let predictor =
        Predictor::from_checkpoint(weights_file, model, Device::Cpu).map_err(Error::from)?;
    let cfg = ServeConfig {
        api_key,
        ..ServeConfig::default()
    };
    let rt = tokio::runtime::Runtime::new().map_err(|e| Error::InvalidConfig(e.to_string()))?;
    rt.block_on(async move {
        let state = AppState::with_config(predictor, "mlp", input_dim, cfg);
        serve_with_shutdown(addr, state, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
    })
    .map_err(|e| Error::InvalidConfig(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_infer::OnnxModel;

    #[test]
    fn cli_train_eval_predict_register_and_export_onnx_end_to_end() {
        let base = std::env::temp_dir().join("zenuro_cli_e2e_test_v2");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let ckpt_dir = base.join("ckpt");
        let track_dir = base.join("runs");
        let reg_dir = base.join("reg");
        let cfg = MlpConfig {
            input_dim: 2,
            hidden_dim: 8,
            output_dim: 1,
            epochs: 400,
            lr: 0.05,
            seed: 42,
            model_name: "xor_cli".into(),
            checkpoint_dir: ckpt_dir.to_string_lossy().into_owned(),
            tracker_dir: Some(track_dir.to_string_lossy().into_owned()),
            registry_dir: Some(reg_dir.to_string_lossy().into_owned()),
            features: vec![
                vec![0.0, 0.0],
                vec![0.0, 1.0],
                vec![1.0, 0.0],
                vec![1.0, 1.0],
            ],
            targets: vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]],
        };
        let cfg_path = base.join("train.json");
        fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

        let train_res = run_train(&cfg_path).unwrap();
        assert!(train_res.run_id.is_some());
        assert_eq!(train_res.model_version, Some(1));
        assert!(train_res.final_loss < 0.05);

        let eval_res = run_eval(&cfg_path, &ckpt_dir).unwrap();
        assert!(eval_res.mse < 0.05);

        let inp_path = base.join("inputs.json");
        fs::write(&inp_path, b"[[0.0, 1.0], [1.0, 1.0]]").unwrap();
        let pred_res = run_predict(&ckpt_dir, &inp_path).unwrap();
        assert!(pred_res.predictions[0][0] > 0.7);
        assert!(pred_res.predictions[1][0] < 0.3);

        let promoted = run_register(&reg_dir, "xor_cli", &ckpt_dir, Some("production")).unwrap();
        assert_eq!(promoted.stage, ModelStage::Production);
        assert!(promoted.checkpoint_sha256.is_some());

        let onnx_path = base.join("xor.onnx");
        let sz = run_export_onnx(&ckpt_dir, &onnx_path).unwrap();
        assert!(sz > 64);
        let onnx_model = OnnxModel::from_file(&onnx_path).unwrap();
        let onnx_out = onnx_model
            .run(&[(
                "input",
                Tensor::from_slice(&[0.0, 1.0, 1.0, 1.0], &[2, 2]).unwrap(),
            )])
            .unwrap();
        assert!((onnx_out.as_slice()[0] - pred_res.predictions[0][0]).abs() < 1e-6);

        let _ = fs::remove_dir_all(&base);
    }
}
