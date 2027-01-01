# `zenuro-registry`

**Path:** [`Zenuro/crates/zenuro-registry`](../Zenuro/crates/zenuro-registry)

Lock-guarded atomic JSON model registry tracking model versions, SHA-256 checkpoint integrity (`checkpoint_sha256`), dataset/run lineage, metadata, and lifecycle promotion stages.

## Exports
- `ModelStage`: `Development`, `Staging`, `Production`, `Archived`
- `ModelLineage`: `dataset_name`, `dataset_fingerprint`, `run_id`, `code_version`
- `ModelVersion`: `model_name`, `version`, `checkpoint_path`, `checkpoint_sha256`, `stage`, `lineage`, `metadata`, `registered_unix_secs`
- `ModelRegistry::open(root)` -> `register(...)`, `promote(name, version, stage)`, `verify_checkpoint(name, version)`, `get(name, version)`, `latest_in_stage(name, stage)`, `list(name)`
- `sha256_hex` / `compute_checkpoint_sha256`
