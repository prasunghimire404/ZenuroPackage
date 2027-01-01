# `zenuro-monitor`

**Path:** [`Zenuro/crates/zenuro-monitor`](../Zenuro/crates/zenuro-monitor)

Structured logging (`tracing`), Prometheus metrics exposition (including bounded sample `p50`/`p95`/`p99` latency percentiles), and feature mean/variance input-drift detection (`z_scores` + `std_ratios`).

## Exports
- `init_tracing()` — initializes `tracing-subscriber` formatter cleanly.
- `MetricsRecorder` — `record_request(latency_ms, is_error)`, `snapshot() -> MetricsSnapshot`, `render_prometheus() -> String` (`zenuro_requests_total`, `zenuro_errors_total`, `zenuro_request_latency_ms_avg`, `zenuro_request_latency_ms_max`, `zenuro_request_latency_ms_p50`, `zenuro_request_latency_ms_p95`, `zenuro_request_latency_ms_p99`).
- `FeatureBaseline::fit(samples)` & `check_drift(batch, z_threshold) -> DriftReport` (`max_z_score`, `z_scores`, `std_ratios`, `drifted_features`).

## Failure Recovery Playbook
1. Inspect `GET /health` and structured `tracing` error logs for worker shutdown (`inference worker stopped`) or shape validation spikes (`400 Bad Request`).
2. Scrape `GET /metrics`: if `zenuro_errors_total` increases or `zenuro_request_latency_ms_max` spikes, verify incoming feature widths and check `FeatureBaseline::check_drift`.
3. Roll back to the prior `Production` model version in `zenuro-registry` (`latest_in_stage(model, ModelStage::Production)`) and restart `zenuro-serve` pointing at its verified `checkpoint_path`.
