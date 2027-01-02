use zenuro_registry::{ModelLineage, ModelRegistry};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all("output")?;
    std::fs::write("output/model.bin", b"demo weights")?;
    let registry = ModelRegistry::open("output/registry")?;
    let lineage = ModelLineage {
        dataset_name: "demo".into(),
        dataset_fingerprint: "abc123".into(),
        run_id: "run-1".into(),
        code_version: "1.0.0".into(),
    };
    let model = registry.register("demo", "output/model.bin", lineage, serde_json::json!({}))?;
    println!("registered version {}", model.version);
    Ok(())
}
