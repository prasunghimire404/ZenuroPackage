use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use zenuro_infer::Predictor;
use zenuro_monitor::MetricsRecorder;
use zenuro_nn::Module;
use zenuro_tensor::Tensor;
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Error)]
pub enum ServeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid request: {0}")]
    BadRequest(String),

    #[error("internal inference error: {0}")]
    Internal(String),
}

pub type ServeResult<T> = std::result::Result<T, ServeError>;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub max_batch_size: usize,
    pub batch_window_ms: u64,
    pub max_body_bytes: usize,
    pub request_timeout_ms: u64,
    pub api_key: Option<String>,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 32,
            batch_window_ms: 5,
            max_body_bytes: 2 * 1024 * 1024,
            request_timeout_ms: 5_000,
            api_key: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PredictRequest {
    pub features: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PredictResponse {
    pub predictions: Vec<Vec<f64>>,
    pub batch_size: usize,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub architecture: String,
    pub total_requests: u64,
    pub error_requests: u64,
}

struct BatchJob {
    rows: Vec<Vec<f64>>,
    reply: oneshot::Sender<Result<Vec<Vec<f64>>, String>>,
}

#[derive(Clone)]
pub struct AppState {
    pub architecture: String,
    pub input_dim: usize,
    pub config: ServeConfig,
    pub metrics: Arc<MetricsRecorder>,
    tx: mpsc::Sender<BatchJob>,
}

impl AppState {
    pub fn from_predictor<M: Module + Send + Sync + 'static>(
        predictor: Predictor<M>,
        architecture: impl Into<String>,
        input_dim: usize,
        max_batch_size: usize,
    ) -> Self {
        let cfg = ServeConfig {
            max_batch_size: max_batch_size.max(1),
            ..ServeConfig::default()
        };
        Self::with_config(predictor, architecture, input_dim, cfg)
    }

    pub fn with_config<M: Module + Send + Sync + 'static>(
        predictor: Predictor<M>,
        architecture: impl Into<String>,
        input_dim: usize,
        config: ServeConfig,
    ) -> Self {
        let (tx, mut rx) = mpsc::channel::<BatchJob>(256);
        let batch_limit = config.max_batch_size.max(1);
        let batch_window = Duration::from_millis(config.batch_window_ms);
        let shared_predictor = Arc::new(predictor);

        tokio::spawn(async move {
            while let Some(first) = rx.recv().await {
                let mut jobs = vec![first];
                let mut total_rows = jobs[0].rows.len();

                if config.batch_window_ms > 0 && total_rows < batch_limit {
                    let deadline = tokio::time::Instant::now() + batch_window;
                    while total_rows < batch_limit {
                        let remaining =
                            deadline.saturating_duration_since(tokio::time::Instant::now());
                        if remaining.is_zero() {
                            break;
                        }
                        match tokio::time::timeout(remaining, rx.recv()).await {
                            Ok(Some(next)) => {
                                total_rows += next.rows.len();
                                jobs.push(next);
                            }
                            _ => break,
                        }
                    }
                } else {
                    while total_rows < batch_limit {
                        match rx.try_recv() {
                            Ok(next) => {
                                total_rows += next.rows.len();
                                jobs.push(next);
                            }
                            Err(_) => break,
                        }
                    }
                }

                let mut flat = Vec::with_capacity(total_rows * input_dim);
                for job in &jobs {
                    for row in &job.rows {
                        flat.extend_from_slice(row);
                    }
                }

                let pred_ref = Arc::clone(&shared_predictor);
                let batch_result = tokio::task::spawn_blocking(move || {
                    let input = Tensor::from_vec(flat, &[total_rows, input_dim])
                        .map_err(|e| e.to_string())?;
                    pred_ref.predict(&input).map_err(|e| e.to_string())
                })
                .await
                .map_err(|e| format!("spawn_blocking join error: {e}"))
                .and_then(|res| res);

                match batch_result {
                    Ok(out) => {
                        let out_cols = out.numel() / total_rows.max(1);
                        let slice = out.as_slice();
                        let mut offset = 0usize;
                        for job in jobs {
                            let n = job.rows.len();
                            let mut resp_rows = Vec::with_capacity(n);
                            for _ in 0..n {
                                resp_rows.push(slice[offset..offset + out_cols].to_vec());
                                offset += out_cols;
                            }
                            let _ = job.reply.send(Ok(resp_rows));
                        }
                    }
                    Err(msg) => {
                        for job in jobs {
                            let _ = job.reply.send(Err(msg.clone()));
                        }
                    }
                }
            }
        });

        Self {
            architecture: architecture.into(),
            input_dim,
            config,
            metrics: Arc::new(MetricsRecorder::new()),
            tx,
        }
    }
}

pub fn build_router(state: AppState) -> Router {
    let limit = state.config.max_body_bytes;
    Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/predict", post(predict_handler))
        .layer(DefaultBodyLimit::max(limit))
        .with_state(state)
}

pub async fn serve(addr: SocketAddr, state: AppState) -> ServeResult<()> {
    serve_with_shutdown(addr, state, std::future::pending()).await
}

pub async fn serve_with_shutdown<F>(
    addr: SocketAddr,
    state: AppState,
    shutdown: F,
) -> ServeResult<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(addr = %addr, "zenuro_serve_listening");
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(())
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    let snap = state.metrics.snapshot();
    Json(HealthResponse {
        status: "ok".to_string(),
        architecture: state.architecture.clone(),
        total_requests: snap.total_requests,
        error_requests: snap.error_requests,
    })
}

async fn metrics_handler(State(state): State<AppState>) -> String {
    state.metrics.render_prometheus()
}

fn check_auth(headers: &HeaderMap, expected_key: Option<&str>) -> bool {
    let Some(expected) = expected_key else {
        return true;
    };
    headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .is_some_and(|token| token == expected)
}

async fn predict_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<PredictRequest>,
) -> Result<Json<PredictResponse>, (StatusCode, String)> {
    let started = Instant::now();
    if !check_auth(&headers, state.config.api_key.as_deref()) {
        state
            .metrics
            .record_request(started.elapsed().as_secs_f64() * 1000.0, true);
        return Err((StatusCode::UNAUTHORIZED, "unauthorized".to_string()));
    }

    if req.features.is_empty() {
        state
            .metrics
            .record_request(started.elapsed().as_secs_f64() * 1000.0, true);
        return Err((
            StatusCode::BAD_REQUEST,
            "features batch must not be empty".to_string(),
        ));
    }
    for (idx, row) in req.features.iter().enumerate() {
        if row.len() != state.input_dim {
            state
                .metrics
                .record_request(started.elapsed().as_secs_f64() * 1000.0, true);
            return Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "row {idx} width {} does not match model input_dim {}",
                    row.len(),
                    state.input_dim
                ),
            ));
        }
        if row.iter().any(|v| !v.is_finite()) {
            state
                .metrics
                .record_request(started.elapsed().as_secs_f64() * 1000.0, true);
            return Err((
                StatusCode::BAD_REQUEST,
                format!("row {idx} contains non-finite value"),
            ));
        }
    }

    let batch_size = req.features.len();
    let (reply_tx, reply_rx) = oneshot::channel();
    if state
        .tx
        .send(BatchJob {
            rows: req.features,
            reply: reply_tx,
        })
        .await
        .is_err()
    {
        state
            .metrics
            .record_request(started.elapsed().as_secs_f64() * 1000.0, true);
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference worker stopped".to_string(),
        ));
    }

    let timeout_dur = Duration::from_millis(state.config.request_timeout_ms);
    match tokio::time::timeout(timeout_dur, reply_rx).await {
        Ok(Ok(Ok(predictions))) => {
            let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
            state.metrics.record_request(latency_ms, false);
            Ok(Json(PredictResponse {
                predictions,
                batch_size,
                latency_ms,
            }))
        }
        Ok(Ok(Err(e))) => {
            state
                .metrics
                .record_request(started.elapsed().as_secs_f64() * 1000.0, true);
            Err((StatusCode::INTERNAL_SERVER_ERROR, e))
        }
        Ok(Err(_)) => {
            state
                .metrics
                .record_request(started.elapsed().as_secs_f64() * 1000.0, true);
            Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                "inference worker dropped response".to_string(),
            ))
        }
        Err(_) => {
            state
                .metrics
                .record_request(started.elapsed().as_secs_f64() * 1000.0, true);
            Err((
                StatusCode::GATEWAY_TIMEOUT,
                "inference request timed out".to_string(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use zenuro_core::Device;
    use zenuro_io::{save_checkpoint, CheckpointMetadata};
    use zenuro_nn::{Linear, Sequential, Tanh};
    use tower::ServiceExt;

    #[tokio::test]
    async fn checkpoint_serving_auth_batching_metrics_and_limits() {
        let mut model = Sequential::new()
            .add(Linear::with_seed(2, 4, 11).unwrap())
            .add(Tanh)
            .add(Linear::with_seed(4, 1, 12).unwrap());
        model.to(Device::Cpu).unwrap();

        let ckpt = std::env::temp_dir().join("zenuro_serve_e2e_test_v2.safetensors");
        let meta = CheckpointMetadata::new("xor_mlp", 42, serde_json::json!({"in": 2, "out": 1}));
        save_checkpoint(&ckpt, &model, &meta).unwrap();

        let fresh = Sequential::new()
            .add(Linear::with_seed(2, 4, 91).unwrap())
            .add(Tanh)
            .add(Linear::with_seed(4, 1, 92).unwrap());
        let predictor = Predictor::from_checkpoint(&ckpt, fresh, Device::Cpu).unwrap();
        let cfg = ServeConfig {
            max_batch_size: 16,
            batch_window_ms: 2,
            max_body_bytes: 1024,
            request_timeout_ms: 2_000,
            api_key: Some("secret-token".into()),
        };
        let state = AppState::with_config(predictor, "xor_mlp", 2, cfg);
        let app = build_router(state);

        // Unauthorized rejected
        let unauth = Request::builder()
            .method("POST")
            .uri("/predict")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"features":[[0.0,1.0]]}"#))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(unauth).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );

        // Concurrent authorized predict requests
        let mut handles = Vec::new();
        for _ in 0..8 {
            let router = app.clone();
            handles.push(tokio::spawn(async move {
                let req = Request::builder()
                    .method("POST")
                    .uri("/predict")
                    .header("content-type", "application/json")
                    .header("authorization", "Bearer secret-token")
                    .body(Body::from(r#"{"features":[[0.0,1.0],[1.0,0.0]]}"#))
                    .unwrap();
                let resp = router.oneshot(req).await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK);
                let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
                let parsed: PredictResponse = serde_json::from_slice(&body).unwrap();
                assert_eq!(parsed.batch_size, 2);
                assert_eq!(parsed.predictions.len(), 2);
            }));
        }
        for h in handles {
            h.await.unwrap();
        }

        // Health & Prometheus metrics percentiles
        let health_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health_resp.status(), StatusCode::OK);

        let metrics_resp = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(metrics_resp.status(), StatusCode::OK);
        let prom = String::from_utf8(
            to_bytes(metrics_resp.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(prom.contains("zenuro_requests_total 9"));
        assert!(prom.contains("zenuro_errors_total 1"));
        assert!(prom.contains("zenuro_request_latency_ms_p95"));

        let _ = std::fs::remove_file(&ckpt);
    }
}
