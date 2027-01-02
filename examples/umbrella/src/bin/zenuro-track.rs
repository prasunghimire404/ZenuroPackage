use zenuro::prelude::*;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let tracker = FileTracker::new("output/runs")?;
    let run = tracker.start_run("demo", 42, serde_json::json!({ "lr": 0.01 }))?;
    tracker.log_metric(&run.run_id, 1, 1, "loss", 0.5)?;
    println!("logged run {}", run.run_id);
    Ok(())
}
