# `zenuro-track`

**Path:** [`Zenuro/crates/zenuro-track`](../Zenuro/crates/zenuro-track)

File-based experiment tracker storing run configs, random seeds, package versions, per-step/epoch metrics, and artifacts under a local tracking directory.

## Exports
- `FileTracker::new(root)`
- `start_run(name, seed, config) -> TrackResult<RunRecord>`
- `log_metric(run_id, step, epoch, name, value) -> TrackResult<()>`
- `save_artifact(run_id, filename, bytes) -> TrackResult<PathBuf>`
- `get_run(run_id)` / `list_runs()` / `compare_runs(run_ids, metric_name)`
