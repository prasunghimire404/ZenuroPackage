use zenuro_core::Result;
use zenuro_plot::render_loss_svg;

fn main() -> Result<()> {
    let svg = render_loss_svg("Training loss", &[1.2, 0.6, 0.25, 0.1], None, 800, 480)?;
    std::fs::write("loss.svg", svg).map_err(|e| zenuro_core::Error::InvalidConfig(e.to_string()))?;
    println!("wrote loss.svg");
    Ok(())
}
