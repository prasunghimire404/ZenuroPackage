use zenuro::prelude::*;
use zenuro::stats::{mean, median};

fn main() -> Result<()> {
    let values = [2.0, 4.0, 4.0, 9.0];
    println!("mean: {}, median: {}", mean(&values)?, median(&values)?);
    Ok(())
}
