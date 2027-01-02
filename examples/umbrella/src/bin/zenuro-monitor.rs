use zenuro::prelude::*;

fn main() {
    let recorder = MetricsRecorder::new();
    recorder.record_request(12.5, false);
    println!("{}", recorder.render_prometheus());
}
