//! File-based experiment tracking for configs, metrics, seeds, and artifacts.
//!
//! ```rust
//! use zenuro_track::FileTracker;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = std::env::temp_dir().join("zenuro_track_doctest");
//! let tracker = FileTracker::new(&dir)?;
//! let run = tracker.start_run("demo", 42, serde_json::json!({ "lr": 0.01 }))?;
//! tracker.log_metric(&run.run_id, 1, 1, "loss", 0.25)?;
//! assert_eq!(tracker.list_runs()?.len(), 1);
//! let _ = std::fs::remove_dir_all(&dir);
//! # Ok(())
//! # }
//! ```

pub mod tracker;

pub use tracker::{FileTracker, MetricPoint, RunRecord, TrackError, TrackResult};
