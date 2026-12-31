use rand::rngs::StdRng;
use rand::Rng;
use zenuro_core::{Error, Result};

#[derive(Debug, Clone, Copy)]
pub enum SamplingStrategy {
    Greedy,
    Temperature(f64),
    TopK { k: usize, temperature: f64 },
    TopP { p: f64, temperature: f64 },
}

fn softmax_probs(logits: &[f64], temperature: f64) -> Result<Vec<f64>> {
    if logits.is_empty() {
        return Err(Error::EmptyTensor);
    }
    if temperature <= 0.0 {
        return Err(Error::InvalidConfig(
            "sampling temperature must be > 0".into(),
        ));
    }
    let scaled: Vec<f64> = logits.iter().map(|&l| l / temperature).collect();
    let max_l = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|&l| (l - max_l).exp()).collect();
    let sum: f64 = exps.iter().sum();
    Ok(exps.into_iter().map(|e| e / sum).collect())
}

fn draw_categorical(indexed_probs: &[(usize, f64)], rng: &mut StdRng) -> usize {
    let total: f64 = indexed_probs.iter().map(|&(_, p)| p).sum();
    let mut r = rng.gen::<f64>() * total;
    for &(idx, p) in indexed_probs {
        r -= p;
        if r <= 0.0 {
            return idx;
        }
    }
    indexed_probs.last().map(|&(idx, _)| idx).unwrap_or(0)
}

pub fn sample_next_token(
    logits: &[f64],
    strategy: SamplingStrategy,
    rng: &mut StdRng,
) -> Result<usize> {
    if logits.is_empty() {
        return Err(Error::EmptyTensor);
    }
    match strategy {
        SamplingStrategy::Greedy => {
            let mut best_idx = 0;
            let mut best_val = logits[0];
            for (i, &v) in logits.iter().enumerate().skip(1) {
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            Ok(best_idx)
        }
        SamplingStrategy::Temperature(temp) => {
            let probs = softmax_probs(logits, temp)?;
            let indexed: Vec<(usize, f64)> = probs.into_iter().enumerate().collect();
            Ok(draw_categorical(&indexed, rng))
        }
        SamplingStrategy::TopK { k, temperature } => {
            if k == 0 {
                return Err(Error::InvalidConfig("top_k k must be > 0".into()));
            }
            let probs = softmax_probs(logits, temperature)?;
            let mut indexed: Vec<(usize, f64)> = probs.into_iter().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            indexed.truncate(k.min(indexed.len()));
            Ok(draw_categorical(&indexed, rng))
        }
        SamplingStrategy::TopP { p, temperature } => {
            if !(0.0 < p && p <= 1.0) {
                return Err(Error::InvalidConfig("top_p p must be in (0.0, 1.0]".into()));
            }
            let probs = softmax_probs(logits, temperature)?;
            let mut indexed: Vec<(usize, f64)> = probs.into_iter().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

            let mut cumulative = 0.0;
            let mut cutoff = 0;
            for (i, &(_, prob)) in indexed.iter().enumerate() {
                cumulative += prob;
                cutoff = i + 1;
                if cumulative >= p {
                    break;
                }
            }
            indexed.truncate(cutoff);
            Ok(draw_categorical(&indexed, rng))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn sampling_strategies_select_valid_tokens() {
        let logits = [0.1, 5.0, 0.2, -1.0];
        let mut rng = StdRng::seed_from_u64(42);

        assert_eq!(
            sample_next_token(&logits, SamplingStrategy::Greedy, &mut rng).unwrap(),
            1
        );
        let t = sample_next_token(&logits, SamplingStrategy::Temperature(0.8), &mut rng).unwrap();
        assert!(t < logits.len());
        let tk = sample_next_token(
            &logits,
            SamplingStrategy::TopK {
                k: 2,
                temperature: 1.0,
            },
            &mut rng,
        )
        .unwrap();
        assert!(tk == 1 || tk == 2);
        let tp = sample_next_token(
            &logits,
            SamplingStrategy::TopP {
                p: 0.9,
                temperature: 1.0,
            },
            &mut rng,
        )
        .unwrap();
        assert!(tp < logits.len());
    }
}
