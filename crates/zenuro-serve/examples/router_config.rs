use zenuro_serve::ServeConfig;

fn main() {
    let config = ServeConfig {
        max_batch_size: 64,
        batch_window_ms: 8,
        api_key: Some("change-me".into()),
        ..ServeConfig::default()
    };
    println!(
        "serving config: batch={}, window={}ms",
        config.max_batch_size, config.batch_window_ms
    );
}
