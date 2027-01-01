use zenuro_cli::MlpConfig;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = MlpConfig {
        input_dim: 2,
        hidden_dim: 8,
        output_dim: 1,
        epochs: 200,
        lr: 0.05,
        seed: 42,
        model_name: "xor-demo".into(),
        checkpoint_dir: "checkpoints/xor-demo".into(),
        tracker_dir: Some("runs".into()),
        registry_dir: None,
        features: vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
        ],
        targets: vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]],
    };
    println!("{}", serde_json::to_string_pretty(&config)?);
    Ok(())
}
