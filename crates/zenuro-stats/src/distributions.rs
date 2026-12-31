use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Bernoulli, Distribution, Exp, Normal, Uniform};
use zenuro_core::{Error, Result};

fn sample_with<D: Distribution<f64>>(n: usize, dist: &D, seed: Option<u64>) -> Vec<f64> {
    match seed {
        Some(s) => {
            let mut rng = StdRng::seed_from_u64(s);
            (0..n).map(|_| dist.sample(&mut rng)).collect()
        }
        None => {
            let mut rng = rand::thread_rng();
            (0..n).map(|_| dist.sample(&mut rng)).collect()
        }
    }
}

pub fn sample_uniform(n: usize, low: f64, high: f64, seed: Option<u64>) -> Result<Vec<f64>> {
    if low >= high {
        return Err(Error::InvalidConfig("uniform low must be < high".into()));
    }
    let dist = Uniform::new(low, high);
    Ok(sample_with(n, &dist, seed))
}

pub fn sample_normal(n: usize, mean: f64, std_dev: f64, seed: Option<u64>) -> Result<Vec<f64>> {
    if std_dev <= 0.0 {
        return Err(Error::InvalidConfig("normal std_dev must be > 0".into()));
    }
    let dist = Normal::new(mean, std_dev)
        .map_err(|e| Error::InvalidConfig(format!("invalid normal params: {e}")))?;
    Ok(sample_with(n, &dist, seed))
}

pub fn sample_exponential(n: usize, lambda: f64, seed: Option<u64>) -> Result<Vec<f64>> {
    if lambda <= 0.0 {
        return Err(Error::InvalidConfig(
            "exponential lambda must be > 0".into(),
        ));
    }
    let dist = Exp::new(lambda)
        .map_err(|e| Error::InvalidConfig(format!("invalid exponential params: {e}")))?;
    Ok(sample_with(n, &dist, seed))
}

pub fn sample_bernoulli(n: usize, p: f64, seed: Option<u64>) -> Result<Vec<f64>> {
    if !(0.0..=1.0).contains(&p) {
        return Err(Error::InvalidConfig(
            "bernoulli p must be in [0.0, 1.0]".into(),
        ));
    }
    let dist = Bernoulli::new(p)
        .map_err(|e| Error::InvalidConfig(format!("invalid bernoulli params: {e}")))?;
    let samples: Vec<f64> = match seed {
        Some(s) => {
            let mut rng = StdRng::seed_from_u64(s);
            (0..n)
                .map(|_| if dist.sample(&mut rng) { 1.0 } else { 0.0 })
                .collect()
        }
        None => {
            let mut rng = rand::thread_rng();
            (0..n)
                .map(|_| if dist.sample(&mut rng) { 1.0 } else { 0.0 })
                .collect()
        }
    };
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_sampling_is_reproducible() {
        let a = sample_normal(10, 0.0, 1.0, Some(42)).unwrap();
        let b = sample_normal(10, 0.0, 1.0, Some(42)).unwrap();
        assert_eq!(a, b);

        let u = sample_uniform(20, -1.0, 1.0, Some(7)).unwrap();
        assert!(u.iter().all(|&v| (-1.0..1.0).contains(&v)));

        let e = sample_exponential(10, 2.0, Some(9)).unwrap();
        assert!(e.iter().all(|&v| v >= 0.0));

        let bern = sample_bernoulli(10, 0.5, Some(11)).unwrap();
        assert!(bern.iter().all(|&v| v == 0.0 || v == 1.0));
    }
}
