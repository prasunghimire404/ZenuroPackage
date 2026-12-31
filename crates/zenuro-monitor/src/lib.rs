//! Structured tracing, Prometheus metrics exposition, and input-drift monitoring for Zenuro.
//!
//! ```rust
//! use zenuro_monitor::MetricsRecorder;
//!
//! let rec = MetricsRecorder::new();
//! rec.record_request(1.5, false);
//! let snap = rec.snapshot();
//! assert_eq!(snap.total_requests, 1);
//! assert!(snap.p95_latency_ms >= 1.5);
//! ```

pub mod monitor;

pub use monitor::{
    init_tracing, DriftReport, FeatureBaseline, MetricsRecorder, MetricsSnapshot, MonitorError,
    MonitorResult,
};
