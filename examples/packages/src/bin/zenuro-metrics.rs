use zenuro_metrics::{accuracy, f1_score};

fn main() -> zenuro_core::Result<()> {
    let actual = [1, 0, 1, 1];
    let predicted = [1, 0, 0, 1];
    println!("accuracy: {:.2}", accuracy(&actual, &predicted)?);
    println!("f1: {:.2}", f1_score(&actual, &predicted, 1)?);
    Ok(())
}
