use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use std::time::{SystemTime, UNIX_EPOCH};
use zenuro::io::{load_checkpoint_file, save_checkpoint, CheckpointMetadata};
use zenuro::optim::{Optimizer, StepLR};
use zenuro::plot::render_loss_svg;
use zenuro::prelude::*;
use zenuro::serve::PredictResponse;
use tower::ServiceExt;

fn temp_workdir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("zenuro_e2e_{tag}_{nanos}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn end_to_end_train_checkpoint_onnx_serve_monitor_plot() {
    let dir = temp_workdir("full");
    let ckpt_dir = dir.join("ckpts");
    let final_ckpt = dir.join("xor_final.safetensors");

    let x = tensor(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2]).unwrap();
    let y = tensor(&[0.0, 1.0, 1.0, 0.0], &[4, 1]).unwrap();

    let mut model = Sequential::new()
        .add(Linear::with_seed(2, 8, 101).unwrap())
        .add(Tanh)
        .add(Linear::with_seed(8, 1, 102).unwrap())
        .add(Sigmoid);

    let mut seen_epochs = Vec::new();
    let history = Trainer::adam(&mut model, 0.05, Loss::Mse)
        .epochs(300)
        .seed(42)
        .scheduler(StepLR::new(0.05, 100, 0.8))
        .clip_grad_norm(2.0)
        .checkpoint_dir(&ckpt_dir, Some(150))
        .restore_best_weights(true)
        .on_epoch(|m| seen_epochs.push(m.epoch))
        .fit(&x, &y)
        .unwrap();

    assert_eq!(seen_epochs.len(), 300);
    assert!(history.best_epoch.unwrap_or(0) >= 1);
    assert!(*history.train_losses.last().unwrap() < 0.05);
    assert!(ckpt_dir.join("best").join("model.safetensors").exists());

    // Save final checkpoint, reload into a fresh model, register + verify SHA-256
    let meta = CheckpointMetadata::new("xor_mlp", 42, serde_json::json!({ "layers": [2, 8, 1] }));
    save_checkpoint(&final_ckpt, &model, &meta).unwrap();

    let registry = ModelRegistry::open(dir.join("registry")).unwrap();
    let entry = registry
        .register(
            "xor_mlp",
            final_ckpt.to_string_lossy().as_ref(),
            ModelLineage {
                dataset_name: "xor".into(),
                dataset_fingerprint: "xor-4x2".into(),
                run_id: "e2e-run-1".into(),
                code_version: "0.1.0".into(),
            },
            serde_json::json!({ "note": "e2e integration test" }),
        )
        .unwrap();
    registry
        .verify_checkpoint(&entry.model_name, entry.version)
        .unwrap();

    let loaded_ckpt = load_checkpoint_file(&final_ckpt).unwrap();
    assert_eq!(loaded_ckpt.metadata.architecture, "xor_mlp");

    // Render SVG loss chart
    let svg = render_loss_svg("XOR Training", &history.train_losses, None, 640, 360).unwrap();
    assert!(svg.contains("<svg"));

    // Verify ONNX round-trip encode & execute for a Linear + Relu head
    let w = tensor(&[2.0, -1.0], &[2, 1]).unwrap();
    let b = tensor(&[0.5], &[1]).unwrap();
    let onnx_bytes = encode_onnx_mlp(&[("fc", &w, &b, Some("Relu"))], "input", "output");
    let onnx = OnnxModel::from_bytes(&onnx_bytes).unwrap();
    let onnx_out = onnx
        .run(&[("input", tensor(&[1.0, 0.5], &[1, 2]).unwrap())])
        .unwrap();
    assert!((onnx_out.as_slice()[0] - 2.0).abs() < 1e-12);

    // Serve over Axum router with API key auth, then check Prometheus metrics & drift
    let predictor = Predictor::new(model, None);
    let optim = Adam::new(predictor.model().parameters(), 0.01);
    optim.zero_grad(); // exercise Optimizer export
    let cfg = ServeConfig {
        max_batch_size: 4,
        batch_window_ms: 2,
        api_key: Some("e2e-key".into()),
        ..ServeConfig::default()
    };
    let state = AppState::with_config(predictor, "xor_mlp", 2, cfg);
    let app = build_router(state.clone());

    let req = Request::builder()
        .method("POST")
        .uri("/predict")
        .header("content-type", "application/json")
        .header("authorization", "Bearer e2e-key")
        .body(Body::from(r#"{"features":[[0.0,1.0],[1.0,0.0]]}"#))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let parsed: PredictResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.batch_size, 2);
    assert!(parsed.predictions[0][0] > 0.7);
    assert!(parsed.predictions[1][0] > 0.7);

    let prom = state.metrics.render_prometheus();
    assert!(prom.contains("zenuro_requests_total 1"));
    assert!(prom.contains("zenuro_request_latency_ms_p95"));

    let baseline = FeatureBaseline::fit(&[vec![0.0, 0.0], vec![1.0, 1.0]]).unwrap();
    let drift = baseline
        .check_drift(&[vec![10.0, 10.0], vec![11.0, 11.0]], 3.0)
        .unwrap();
    assert!(!drift.drifted_features.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}
