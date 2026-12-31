use crate::traits::{check_2d, Clusterer};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone)]
pub struct KMeans {
    pub k: usize,
    pub max_iter: usize,
    pub tol: f64,
    pub seed: u64,
    pub centroids: Vec<Vec<f64>>,
    pub inertia: f64,
    fitted: bool,
}

impl KMeans {
    pub fn new(k: usize) -> Result<Self> {
        if k == 0 {
            return Err(Error::InvalidConfig("KMeans k must be > 0".into()));
        }
        Ok(Self {
            k,
            max_iter: 100,
            tol: 1e-6,
            seed: 42,
            centroids: Vec::new(),
            inertia: 0.0,
            fitted: false,
        })
    }

    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter.max(1);
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()
}

impl Clusterer for KMeans {
    fn fit(&mut self, x: &Tensor) -> Result<()> {
        let (n, d) = check_2d(x)?;
        if self.k > n {
            return Err(Error::InvalidConfig(
                "KMeans k cannot exceed number of samples".into(),
            ));
        }
        let data = x.as_slice();
        let mut indices: Vec<usize> = (0..n).collect();
        let mut rng = StdRng::seed_from_u64(self.seed);
        indices.shuffle(&mut rng);

        let mut centroids: Vec<Vec<f64>> = indices
            .iter()
            .take(self.k)
            .map(|&idx| data[idx * d..(idx + 1) * d].to_vec())
            .collect();

        let mut labels = vec![0usize; n];
        for _ in 0..self.max_iter {
            let mut changed = false;
            for r in 0..n {
                let row = &data[r * d..(r + 1) * d];
                let mut best_c = 0;
                let mut best_d = f64::INFINITY;
                for (c, cent) in centroids.iter().enumerate() {
                    let dist = sq_dist(row, cent);
                    if dist < best_d {
                        best_d = dist;
                        best_c = c;
                    }
                }
                if labels[r] != best_c {
                    labels[r] = best_c;
                    changed = true;
                }
            }

            let mut sums = vec![vec![0.0; d]; self.k];
            let mut counts = vec![0usize; self.k];
            for r in 0..n {
                let c = labels[r];
                counts[c] += 1;
                let row = &data[r * d..(r + 1) * d];
                for j in 0..d {
                    sums[c][j] += row[j];
                }
            }

            let mut shift = 0.0;
            for c in 0..self.k {
                if counts[c] > 0 {
                    let mut next = vec![0.0; d];
                    for j in 0..d {
                        next[j] = sums[c][j] / (counts[c] as f64);
                    }
                    shift += sq_dist(&centroids[c], &next);
                    centroids[c] = next;
                }
            }

            if !changed || shift <= self.tol {
                break;
            }
        }

        let mut inertia = 0.0;
        for r in 0..n {
            let row = &data[r * d..(r + 1) * d];
            inertia += sq_dist(row, &centroids[labels[r]]);
        }

        self.centroids = centroids;
        self.inertia = inertia;
        self.fitted = true;
        Ok(())
    }

    fn predict(&self, x: &Tensor) -> Result<Vec<usize>> {
        if !self.fitted {
            return Err(Error::InvalidConfig("KMeans is not fitted".into()));
        }
        let (n, d) = check_2d(x)?;
        if d != self.centroids[0].len() {
            return Err(Error::ShapeMismatch {
                expected: vec![n, self.centroids[0].len()],
                got: vec![n, d],
            });
        }
        let data = x.as_slice();
        let mut labels = Vec::with_capacity(n);
        for r in 0..n {
            let row = &data[r * d..(r + 1) * d];
            let mut best_c = 0;
            let mut best_d = f64::INFINITY;
            for (c, cent) in self.centroids.iter().enumerate() {
                let dist = sq_dist(row, cent);
                if dist < best_d {
                    best_d = dist;
                    best_c = c;
                }
            }
            labels.push(best_c);
        }
        Ok(labels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Device;

    #[test]
    fn kmeans_clusters_separable_groups() {
        let x = Tensor::from_vec(vec![0.0, 0.0, 0.2, 0.1, 10.0, 10.0, 10.2, 9.9], &[4, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut km = KMeans::new(2).unwrap().seed(7);
        let labels = km.fit_predict(&x).unwrap();
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[0], labels[2]);
        assert!(km.inertia < 0.2);
    }
}
