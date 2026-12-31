use zenuro_registry::{ModelLineage, ModelRegistry, ModelStage};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    std::fs::write("demo-checkpoint.bin", b"example weights")?;
    let registry = ModelRegistry::open("demo-registry")?;
    let model = registry.register(
        "demo-model",
        "demo-checkpoint.bin",
        ModelLineage {
            dataset_name: "toy-data".into(),
            dataset_fingerprint: "toy-v1".into(),
            run_id: "run-demo".into(),
            code_version: "0.1.0".into(),
        },
        serde_json::json!({"purpose": "example"}),
    )?;
    registry.promote(&model.model_name, model.version, ModelStage::Staging)?;
    println!("registered {} v{}", model.model_name, model.version);
    Ok(())
}
