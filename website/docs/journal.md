# Zenuro Engineering Journal

## 2026-11 — Stages S1 to S7: Core Through Transformers
- Established virtual workspace in `Zenuro/` with `zenuro-core`, `zenuro-math`, `zenuro-tensor`, `zenuro-autograd`, `zenuro-loss`, `zenuro-optim`, `zenuro-nn`, `zenuro-train`.
- Delivered XOR, linear regression, logistic regression, and tabular MLP milestones via Python-simple `zenuro::prelude` API.
- Built `zenuro-metrics`, `zenuro-data`, `zenuro-preprocess`, `zenuro-stats`, `zenuro-classic`, `zenuro-tokenizer`, and `zenuro-transformer`.

## 2026-12 — Stage S8 & Data Ingestion Upgrade
- Optimized `zenuro-math::matmul` (`BLOCK = 32`, `rayon` threshold `128^3`) and built `zenuro-gpu` (`Backend`, `CpuBackend`, `WgpuBackend`, `GpuBuffer`, WGSL kernels).
- Measured `512x512` matmul speedup on RTX 4060 Laptop GPU (~46.6x kernel-only, ~6.92x end-to-end with transfer).
- Upgraded `zenuro-data` with layered `DataSource`, pre-allocation `Limits`, neutral `DecodedData`, `FormatRegistry`, and in-house parsers (CSV/TSV, `.npy`, IDX, text, Safetensors, JSONL, WAV, BMP/PPM, edge lists) verified with oracle crates and `proptest`.

## 2026-12 — Audit Remediation: GPU Residency, Trainer, Model Ops, Serving Hardening & Hygiene
- **GPU Execution (`zenuro-tensor` + `zenuro-gpu`):** Replaced CPU-only `Device::Gpu` labeling with real `wgpu` VRAM `GpuBuffer` residency, lazy `OnceLock<Vec<f64>>` host readback, and WGSL kernels (`add`/`sub`/`mul`/`div`, 2D `matmul`, `sum_all`, `max_all`); kept `Device::Auto` defaulting to `Device::Cpu` unless `ZENURO_DEVICE=gpu:N`.
- **Training & Models:** Wired `LrScheduler`, gradient norm/value clipping, best-weight restoration on early stopping, `EpochMetrics` callbacks, `tracing::info!` logging, and checkpoint saving into `Trainer`; expanded ONNX (`Clip`, `Flatten`, `Reshape`, `Transpose`, `Gather`, `LayerNormalization`, `Conv`), `zenuro-vision` (`MaxPool2d`, `AvgPool2d`, `BatchNorm2d`), `zenuro-transformer` (`KvCache`), and `zenuro-quant` (per-channel `int8`, packed `int4`).
- **Production & Hygiene:** Added `spawn_blocking` offloading, `batch_window_ms`, Bearer auth, body limits, timeouts, and graceful shutdown to `zenuro-serve`; latency percentiles + variance drift to `zenuro-monitor`; locked atomic writes + SHA-256 verification to `zenuro-registry`; `register`/`export`/`serve` subcommands to `zenuro-cli`; runnable doc-tests, 4 new Criterion benchmark suites, `e2e_workflow` integration test, `LICENSE`, `rust-toolchain.toml`, `rustfmt.toml`, and `Zenuro/deny.toml`.

## 2026-12-03 — Stage S12 (T12.1) Verification, Release Examples & Doc Sync
- Pinned Rust toolchain to `1.98.1` (`rust-toolchain.toml`, workspace `rust-version`, and `.github/workflows/ci.yml`), added `EmbarkStudios/cargo-deny-action@v2` to CI, added explicit adapter/skip reporting to GPU tests, and added runnable doc-test examples to all remaining public library crates.
- Synced `README.md`, `docs/README.md`, `docs/environment.md`, `Research/packages.md`, `Research/roadmap-1-learning-and-project-work.md`, `Research/roadmap-2-framework-and-packages.md`, and `Research/task.md` (`zenuro export` command naming, `S13` GUI naming, and exact crate/test counts).
- Ran all 6 examples under `cargo run --manifest-path Zenuro/Cargo.toml --release -p zenuro --example <name>`:
  - `xor`: final MSE loss `0.000046` (`[0.0074, 0.9926, 0.9933, 0.0055]`)
  - `linear_regression`: final MSE `0.00000000`, learned weights `[3.0000, -2.0000]`, bias `0.5000`
  - `logistic_regression`: accuracy `40/40`
  - `mlp_tabular`: converged in `34` epochs, val loss `0.00000`, accuracy `30/30`
  - `char_lm`: `150` epochs, loss `2.6423 -> 0.0387`, sampled `"to be that is the questi"`
  - `small_transformer`: `80` epochs, `train_loss` `4.0885 -> 0.0009`, `val_loss` `2.4893`, generated `"zenuro builds tensors and trans"`
