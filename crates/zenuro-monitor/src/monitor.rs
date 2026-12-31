use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use thiserror::Error;

const MAX_LATENCY_SAMPLES: usize = 4096;

#[derive(Debug, Error)]
pub enum MonitorError {
    #[error("empty baseline samples")]
    EmptySamples,

    #[error("feature width mismatch: expected {expected}, got {got}")]
    WidthMismatch { expected: usize, got: usize },
}

pub type MonitorResult<T> = std::result::Result<T, MonitorError>;

pub fn init_tracing() {
    let _ = tracing_subscriber::fmt().with_target(false).try_init();
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricsSnapshot {
    pub total_requests: u64,
    pub error_requests: u64,
    pub avg_latency_ms: f64,
    pub max_latency_ms: f64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub p99_latency_ms: f64,
}

#[derive(Debug, Default)]
pub struct MetricsRecorder {
    total_requests: AtomicU64,
    error_requests: AtomicU64,
    latency_micros_sum: AtomicU64,
    latency_micros_max: AtomicU64,
    samples_ms: Mutex<Vec<f64>>,
}

impl MetricsRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_request(&self, latency_ms: f64, is_error: bool) {
        let clamped = latency_ms.max(0.0);
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        if is_error {
            self.error_requests.fetch_add(1, Ordering::Relaxed);
        }
        let us = (clamped * 1000.0).round() as u64;
        self.latency_micros_sum.fetch_add(us, Ordering::Relaxed);
        self.latency_micros_max.fetch_max(us, Ordering::Relaxed);
        if let Ok(mut guard) = self.samples_ms.lock() {
            if guard.len() >= MAX_LATENCY_SAMPLES {
                guard.remove(0);
            }
            guard.push(clamped);
        }
        tracing::info!(
            latency_ms = clamped,
            is_error = is_error,
            "request_recorded"
        );
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        let total = self.total_requests.load(Ordering::Relaxed);
        let errors = self.error_requests.load(Ordering::Relaxed);
        let sum_us = self.latency_micros_sum.load(Ordering::Relaxed);
        let max_us = self.latency_micros_max.load(Ordering::Relaxed);
        let avg_latency_ms = if total == 0 {
            0.0
        } else {
            (sum_us as f64) / (total as f64 * 1000.0)
        };
        let mut sorted = self
            .samples_ms
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default();
        sorted.sort_by(f64::total_cmp);
        MetricsSnapshot {
            total_requests: total,
            error_requests: errors,
            avg_latency_ms,
            max_latency_ms: (max_us as f64) / 1000.0,
            p50_latency_ms: percentile(&sorted, 0.50),
            p95_latency_ms: percentile(&sorted, 0.95),
            p99_latency_ms: percentile(&sorted, 0.99),
        }
    }

    pub fn render_prometheus(&self) -> String {
        let snap = self.snapshot();
        format!(
            "# HELP zenuro_requests_total Total inference requests handled.\n\
             # TYPE zenuro_requests_total counter\n\
             zenuro_requests_total {}\n\
             # HELP zenuro_errors_total Total failed inference requests.\n\
             # TYPE zenuro_errors_total counter\n\
             zenuro_errors_total {}\n\
             # HELP zenuro_request_latency_ms_avg Average inference request latency in milliseconds.\n\
             # TYPE zenuro_request_latency_ms_avg gauge\n\
             zenuro_request_latency_ms_avg {:.6}\n\
             # HELP zenuro_request_latency_ms_p50 p50 inference request latency in milliseconds.\n\
             # TYPE zenuro_request_latency_ms_p50 gauge\n\
             zenuro_request_latency_ms_p50 {:.6}\n\
             # HELP zenuro_request_latency_ms_p95 p95 inference request latency in milliseconds.\n\
             # TYPE zenuro_request_latency_ms_p95 gauge\n\
             zenuro_request_latency_ms_p95 {:.6}\n\
             # HELP zenuro_request_latency_ms_p99 p99 inference request latency in milliseconds.\n\
             # TYPE zenuro_request_latency_ms_p99 gauge\n\
             zenuro_request_latency_ms_p99 {:.6}\n\
             # HELP zenuro_request_latency_ms_max Max inference request latency in milliseconds.\n\
             # TYPE zenuro_request_latency_ms_max gauge\n\
             zenuro_request_latency_ms_max {:.6}\n",
            snap.total_requests,
            snap.error_requests,
            snap.avg_latency_ms,
            snap.p50_latency_ms,
            snap.p95_latency_ms,
            snap.p99_latency_ms,
            snap.max_latency_ms
        )
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureBaseline {
    pub means: Vec<f64>,
    pub stds: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftReport {
    pub max_z_score: f64,
    pub z_scores: Vec<f64>,
    pub std_ratios: Vec<f64>,
    pub drifted_features: Vec<usize>,
}

impl FeatureBaseline {
    pub fn fit(samples: &[Vec<f64>]) -> MonitorResult<Self> {
        if samples.is_empty() || samples[0].is_empty() {
            return Err(MonitorError::EmptySamples);
        }
        let cols = samples[0].len();
        let n = samples.len() as f64;
        let mut means = vec![0.0; cols];
        for row in samples {
            if row.len() != cols {
                return Err(MonitorError::WidthMismatch {
                    expected: cols,
                    got: row.len(),
                });
            }
            for (c, &v) in row.iter().enumerate() {
                means[c] += v;
            }
        }
        for m in &mut means {
            *m /= n;
        }
        let mut vars = vec![0.0; cols];
        for row in samples {
            for (c, &v) in row.iter().enumerate() {
                let d = v - means[c];
                vars[c] += d * d;
            }
        }
        let stds = vars.into_iter().map(|v| (v / n).sqrt().max(1e-6)).collect();
        Ok(Self { means, stds })
    }

    pub fn check_drift(&self, batch: &[Vec<f64>], z_threshold: f64) -> MonitorResult<DriftReport> {
        if batch.is_empty() {
            return Err(MonitorError::EmptySamples);
        }
        let cols = self.means.len();
        let mut batch_means = vec![0.0; cols];
        for row in batch {
            if row.len() != cols {
                return Err(MonitorError::WidthMismatch {
                    expected: cols,
                    got: row.len(),
                });
            }
            for (c, &v) in row.iter().enumerate() {
                batch_means[c] += v;
            }
        }
        let n = batch.len() as f64;
        for m in &mut batch_means {
            *m /= n;
        }
        let mut batch_vars = vec![0.0; cols];
        for row in batch {
            for (c, &v) in row.iter().enumerate() {
                let d = v - batch_means[c];
                batch_vars[c] += d * d;
            }
        }

        let mut z_scores = Vec::with_capacity(cols);
        let mut std_ratios = Vec::with_capacity(cols);
        let mut drifted = Vec::new();
        let mut max_z = 0.0f64;

        for c in 0..cols {
            let z = (batch_means[c] - self.means[c]).abs() / self.stds[c];
            let batch_std = (batch_vars[c] / n).sqrt().max(1e-6);
            let ratio = batch_std / self.stds[c];
            if z > max_z {
                max_z = z;
            }
            if z >= z_threshold || (batch.len() > 1 && ratio >= z_threshold) {
                drifted.push(c);
            }
            z_scores.push(z);
            std_ratios.push(ratio);
        }

        if !drifted.is_empty() {
            tracing::warn!(drifted_features = ?drifted, max_z = max_z, "input_drift_detected");
        }
        Ok(DriftReport {
            max_z_score: max_z,
            z_scores,
            std_ratios,
            drifted_features: drifted,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prometheus_metrics_percentiles_and_drift_detection() {
        let rec = MetricsRecorder::new();
        for lat in [1.0, 2.0, 3.0, 4.0, 10.0] {
            rec.record_request(lat, false);
        }
        rec.record_request(2.5, true);
        let snap = rec.snapshot();
        assert_eq!(snap.total_requests, 6);
        assert_eq!(snap.error_requests, 1);
        assert!(snap.p95_latency_ms >= snap.p50_latency_ms);
        assert!(snap.p99_latency_ms >= snap.p95_latency_ms);

        let prom = rec.render_prometheus();
        assert!(prom.contains("zenuro_requests_total 6"));
        assert!(prom.contains("zenuro_request_latency_ms_p95"));

        let train = vec![vec![0.0, 10.0], vec![1.0, 11.0], vec![-1.0, 9.0]];
        let baseline = FeatureBaseline::fit(&train).unwrap();
        let ok = baseline.check_drift(&[vec![0.1, 10.2]], 3.0).unwrap();
        assert!(ok.drifted_features.is_empty());

        let shifted = baseline.check_drift(&[vec![100.0, 10.0]], 3.0).unwrap();
        assert_eq!(shifted.drifted_features, vec![0]);
    }
}
