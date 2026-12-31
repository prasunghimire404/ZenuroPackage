use zenuro_core::Result;
use zenuro_stats::{mean, pearson_corr, sample_normal, t_test_two_sample};

fn main() -> Result<()> {
    let a = sample_normal(30, 10.0, 1.0, Some(1))?;
    let b = sample_normal(30, 12.0, 1.0, Some(2))?;
    println!(
        "mean(a)={:.3}, corr={:.3}",
        mean(&a)?,
        pearson_corr(&a, &b)?
    );

    let res = t_test_two_sample(&a, &b)?;
    println!("t={:.3}, p={:.6}", res.statistic, res.p_value);
    Ok(())
}
