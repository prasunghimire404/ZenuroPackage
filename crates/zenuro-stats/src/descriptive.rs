use zenuro_core::{Error, Result};

pub fn mean(x: &[f64]) -> Result<f64> {
    if x.is_empty() {
        return Err(Error::EmptyTensor);
    }
    Ok(x.iter().sum::<f64>() / (x.len() as f64))
}

pub fn variance(x: &[f64], ddof: usize) -> Result<f64> {
    if x.is_empty() {
        return Err(Error::EmptyTensor);
    }
    if x.len() <= ddof {
        return Err(Error::InvalidConfig(format!(
            "cannot compute variance with len {} and ddof {}",
            x.len(),
            ddof
        )));
    }
    let m = mean(x)?;
    let ss: f64 = x.iter().map(|&v| (v - m) * (v - m)).sum();
    Ok(ss / ((x.len() - ddof) as f64))
}

pub fn std_dev(x: &[f64], ddof: usize) -> Result<f64> {
    Ok(variance(x, ddof)?.sqrt())
}

pub fn quantile(x: &[f64], q: f64) -> Result<f64> {
    if x.is_empty() {
        return Err(Error::EmptyTensor);
    }
    if !(0.0..=1.0).contains(&q) {
        return Err(Error::InvalidConfig(
            "quantile q must be in [0.0, 1.0]".into(),
        ));
    }
    let mut sorted = x.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return Ok(sorted[0]);
    }
    let pos = q * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    Ok(sorted[lo] * (1.0 - frac) + sorted[hi] * frac)
}

pub fn median(x: &[f64]) -> Result<f64> {
    quantile(x, 0.5)
}

pub fn pearson_corr(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.is_empty() {
        return Err(Error::EmptyTensor);
    }
    if x.len() != y.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![x.len()],
            got: vec![y.len()],
        });
    }
    let mx = mean(x)?;
    let my = mean(y)?;
    let mut cov = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mx;
        let dy = yi - my;
        cov += dx * dy;
        sx += dx * dx;
        sy += dy * dy;
    }
    let denom = (sx * sy).sqrt();
    if denom == 0.0 {
        return Err(Error::NumericalError(
            "zero variance in pearson_corr input".into(),
        ));
    }
    Ok((cov / denom).clamp(-1.0, 1.0))
}

fn average_ranks(x: &[f64]) -> Vec<f64> {
    let mut indexed: Vec<(usize, f64)> = x.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut ranks = vec![0.0; x.len()];
    let mut i = 0;
    while i < indexed.len() {
        let mut j = i + 1;
        while j < indexed.len() && indexed[j].1 == indexed[i].1 {
            j += 1;
        }
        let avg_rank = ((i + j - 1) as f64) * 0.5 + 1.0;
        for k in i..j {
            ranks[indexed[k].0] = avg_rank;
        }
        i = j;
    }
    ranks
}

pub fn spearman_corr(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![x.len()],
            got: vec![y.len()],
        });
    }
    let rx = average_ranks(x);
    let ry = average_ranks(y);
    pearson_corr(&rx, &ry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Tolerance;

    #[test]
    fn descriptive_stats_and_correlation() {
        let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let tol = Tolerance::F64_DEFAULT;
        assert!(tol.is_close(mean(&data).unwrap(), 5.0));
        assert!(tol.is_close(variance(&data, 0).unwrap(), 4.0));
        assert!(tol.is_close(std_dev(&data, 0).unwrap(), 2.0));
        assert!(tol.is_close(median(&data).unwrap(), 4.5));
        assert!(tol.is_close(quantile(&data, 0.0).unwrap(), 2.0));
        assert!(tol.is_close(quantile(&data, 1.0).unwrap(), 9.0));

        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [2.0, 4.0, 6.0, 8.0, 10.0];
        let y_monotone = [1.0, 2.0, 10.0, 20.0, 100.0];
        assert!(tol.is_close(pearson_corr(&x, &y).unwrap(), 1.0));
        assert!(tol.is_close(spearman_corr(&x, &y_monotone).unwrap(), 1.0));
    }
}
