use zenuro_track::FileTracker;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tracker = FileTracker::new("runs")?;
    let run = tracker.start_run("baseline", 42, serde_json::json!({"lr": 0.01}))?;
    tracker.log_metric(&run.run_id, 1, 1, "loss", 0.42)?;
    println!("recorded run {}", run.run_id);
    Ok(())
}
