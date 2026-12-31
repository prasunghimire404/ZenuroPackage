use zenuro_monitor::MetricsRecorder;

fn main() {
    let metrics = MetricsRecorder::new();
    metrics.record_request(12.4, false);
    metrics.record_request(31.8, true);
    println!("{}", metrics.render_prometheus());
}
