# `zenuro-stats`

**Path:** [`Zenuro/crates/zenuro-stats`](../Zenuro/crates/zenuro-stats)

`zenuro-stats` provides descriptive statistics, correlation coefficients, seeded probability distribution sampling, and hypothesis tests with p-value computation.

## Dependencies

- `zenuro-core`, `rand`, `rand_distr`

---

## Modules & Exports

- `descriptive` -> `mean`, `variance`, `std_dev`, `quantile`, `median`, `pearson_corr`, `spearman_corr`
- `distributions` -> `sample_uniform`, `sample_normal`, `sample_exponential`, `sample_bernoulli`
- `tests` -> `t_test_one_sample`, `t_test_two_sample`, `chi_square_gof`, `TestResult`

---

## API Reference

### Descriptive & Correlation

- `mean(x: &[f64]) -> Result<f64>`
- `variance(x: &[f64], ddof: usize) -> Result<f64>`
- `std_dev(x: &[f64], ddof: usize) -> Result<f64>`
- `quantile(x: &[f64], q: f64) -> Result<f64>`, `median(x: &[f64]) -> Result<f64>`
- `pearson_corr(x: &[f64], y: &[f64]) -> Result<f64>`, `spearman_corr(x: &[f64], y: &[f64]) -> Result<f64>`

### Seeded Sampling

- `sample_uniform(n, low, high, seed)`
- `sample_normal(n, mean, std_dev, seed)`
- `sample_exponential(n, lambda, seed)`
- `sample_bernoulli(n, p, seed)`

### Hypothesis Tests

All return `Result<TestResult>` where `TestResult { statistic, p_value, df }`:
- `t_test_one_sample(x, pop_mean)`
- `t_test_two_sample(x, y)` (Welch's independent two-sample t-test)
- `chi_square_gof(observed, expected)` (Pearson chi-square goodness-of-fit)

---

## Usage Example

```rust
use zenuro_core::Result;
use zenuro_stats::{mean, pearson_corr, sample_normal, t_test_two_sample};

fn main() -> Result<()> {
    let a = sample_normal(30, 10.0, 1.0, Some(1))?;
    let b = sample_normal(30, 12.0, 1.0, Some(2))?;
    println!("mean(a)={:.3}, corr={:.3}", mean(&a)?, pearson_corr(&a, &b)?);

    let res = t_test_two_sample(&a, &b)?;
    println!("t={:.3}, p={:.6}", res.statistic, res.p_value);
    Ok(())
}
```
