use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

static RUN_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Error)]
pub enum TrackError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("run '{0}' not found")]
    NotFound(String),
}

pub type TrackResult<T> = std::result::Result<T, TrackError>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricPoint {
    pub step: usize,
    pub epoch: usize,
    pub name: String,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    pub run_id: String,
    pub name: String,
    pub seed: u64,
    pub zenuro_version: String,
    pub config: serde_json::Value,
    pub metrics: Vec<MetricPoint>,
    pub artifacts: Vec<String>,
    pub created_unix_secs: u64,
}

#[derive(Debug, Clone)]
pub struct FileTracker {
    root: PathBuf,
}

impl FileTracker {
    pub fn new(root: impl Into<PathBuf>) -> TrackResult<Self> {
        let root = root.into();
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    pub fn start_run(
        &self,
        name: impl Into<String>,
        seed: u64,
        config: serde_json::Value,
    ) -> TrackResult<RunRecord> {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let seq = RUN_SEQ.fetch_add(1, Ordering::Relaxed);
        let run_id = format!("run-{ts}-{seq:04}");
        let record = RunRecord {
            run_id: run_id.clone(),
            name: name.into(),
            seed,
            zenuro_version: env!("CARGO_PKG_VERSION").to_string(),
            config,
            metrics: Vec::new(),
            artifacts: Vec::new(),
            created_unix_secs: ts,
        };
        let run_dir = self.root.join(&run_id);
        fs::create_dir_all(run_dir.join("artifacts"))?;
        self.write_run(&record)?;
        Ok(record)
    }

    pub fn log_metric(
        &self,
        run_id: &str,
        step: usize,
        epoch: usize,
        name: impl Into<String>,
        value: f64,
    ) -> TrackResult<()> {
        let mut record = self.get_run(run_id)?;
        record.metrics.push(MetricPoint {
            step,
            epoch,
            name: name.into(),
            value,
        });
        self.write_run(&record)
    }

    pub fn save_artifact(
        &self,
        run_id: &str,
        filename: &str,
        bytes: &[u8],
    ) -> TrackResult<PathBuf> {
        let mut record = self.get_run(run_id)?;
        let safe_name = Path::new(filename)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("artifact.bin")
            .to_string();
        let artifact_path = self.root.join(run_id).join("artifacts").join(&safe_name);
        fs::write(&artifact_path, bytes)?;
        if !record.artifacts.contains(&safe_name) {
            record.artifacts.push(safe_name);
            self.write_run(&record)?;
        }
        Ok(artifact_path)
    }

    pub fn get_run(&self, run_id: &str) -> TrackResult<RunRecord> {
        let path = self.root.join(run_id).join("run.json");
        if !path.exists() {
            return Err(TrackError::NotFound(run_id.to_string()));
        }
        let bytes = fs::read(path)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub fn list_runs(&self) -> TrackResult<Vec<RunRecord>> {
        let mut out: Vec<RunRecord> = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                let run_file = entry.path().join("run.json");
                if run_file.exists() {
                    let bytes = fs::read(run_file)?;
                    out.push(serde_json::from_slice(&bytes)?);
                }
            }
        }
        out.sort_by(|a, b| a.run_id.cmp(&b.run_id));
        Ok(out)
    }

    pub fn compare_runs(
        &self,
        run_ids: &[&str],
        metric_name: &str,
    ) -> TrackResult<Vec<(String, Option<f64>)>> {
        let mut result = Vec::with_capacity(run_ids.len());
        for &id in run_ids {
            let run = self.get_run(id)?;
            let last_val = run
                .metrics
                .iter()
                .rev()
                .find(|m| m.name == metric_name)
                .map(|m| m.value);
            result.push((run.run_id, last_val));
        }
        Ok(result)
    }

    fn write_run(&self, record: &RunRecord) -> TrackResult<()> {
        let path = self.root.join(&record.run_id).join("run.json");
        fs::write(path, serde_json::to_vec_pretty(record)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_records_lists_and_compares_runs() {
        let dir = std::env::temp_dir().join("zenuro_track_unit_test");
        let _ = fs::remove_dir_all(&dir);
        let tracker = FileTracker::new(&dir).unwrap();

        let r1 = tracker
            .start_run("xor_a", 42, serde_json::json!({ "lr": 0.05 }))
            .unwrap();
        let r2 = tracker
            .start_run("xor_b", 43, serde_json::json!({ "lr": 0.01 }))
            .unwrap();

        tracker.log_metric(&r1.run_id, 10, 1, "loss", 0.12).unwrap();
        tracker.log_metric(&r2.run_id, 10, 1, "loss", 0.34).unwrap();
        let art = tracker
            .save_artifact(&r1.run_id, "notes.txt", b"ok")
            .unwrap();
        assert!(art.exists());

        let runs = tracker.list_runs().unwrap();
        assert_eq!(runs.len(), 2);

        let cmp = tracker
            .compare_runs(&[&r1.run_id, &r2.run_id], "loss")
            .unwrap();
        assert_eq!(cmp[0].1, Some(0.12));
        assert_eq!(cmp[1].1, Some(0.34));

        let _ = fs::remove_dir_all(&dir);
    }
}
