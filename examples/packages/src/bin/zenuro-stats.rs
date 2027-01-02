use zenuro_stats::{mean, median};

fn main() -> zenuro_core::Result<()> {
    let values = [2.0, 4.0, 4.0, 9.0];
    println!("mean: {}, median: {}", mean(&values)?, median(&values)?);
    Ok(())
}
