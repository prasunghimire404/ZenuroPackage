# `zenuro-serve`

**Path:** [`Zenuro/crates/zenuro-serve`](../Zenuro/crates/zenuro-serve)

Axum + Tokio HTTP model-serving server with `spawn_blocking` prediction offloading, configurable batch-wait window (`batch_window_ms`), request body limit, request timeout (`504`), Bearer `api_key` auth (`401`), health checks, Prometheus `/metrics`, and graceful shutdown (`serve_with_shutdown`).

## Configuration & Endpoints
- `ServeConfig`: `max_batch_size`, `batch_window_ms`, `max_body_bytes`, `request_timeout_ms`, `api_key` (`AppState::with_config`)
- `GET /health` -> `HealthResponse` (`status`, `architecture`, `total_requests`, `error_requests`)
- `POST /predict` -> validates auth (if `api_key` configured) and non-empty finite `features: Vec<Vec<f64>>` matching `input_dim`, batches across `batch_window_ms` onto `AppState` worker (`spawn_blocking`), returns `PredictResponse` (`predictions`, `batch_size`, `latency_ms`)
- `GET /metrics` -> Prometheus exposition output via `zenuro-monitor::MetricsRecorder` (`p50`/`p95`/`p99`)

## Deployment Steps
1. Train & validate a checkpoint bundle (`model.safetensors` + `config.json`) via `zenuro train`.
2. Initialize `Predictor::from_checkpoint(...)`, wrap in `AppState::from_predictor(predictor, arch, input_dim, max_batch_size)`, and call `serve(addr, state).await`.
3. Verify readiness via `GET /health` and scrape `GET /metrics` from Prometheus.
