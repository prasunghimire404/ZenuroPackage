use zenuro::prelude::*;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all("output")?;
    plot_loss_curves("output/loss.svg", "Training loss", &[1.0, 0.5, 0.2], None)?;
    println!("saved output/loss.svg");
    Ok(())
}
