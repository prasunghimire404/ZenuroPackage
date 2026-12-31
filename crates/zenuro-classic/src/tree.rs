use crate::traits::{check_2d, check_xy, Classifier};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone)]
enum TreeNode {
    Leaf(usize),
    Split {
        feature: usize,
        threshold: f64,
        left: Box<TreeNode>,
        right: Box<TreeNode>,
    },
}

#[derive(Debug, Clone)]
pub struct DecisionTreeClassifier {
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub max_features: Option<usize>,
    pub seed: u64,
    root: Option<TreeNode>,
    n_features: usize,
}

impl Default for DecisionTreeClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl DecisionTreeClassifier {
    pub fn new() -> Self {
        Self {
            max_depth: 10,
            min_samples_split: 2,
            max_features: None,
            seed: 42,
            root: None,
            n_features: 0,
        }
    }

    pub fn max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth.max(1);
        self
    }

    pub fn min_samples_split(mut self, min_samples_split: usize) -> Self {
        self.min_samples_split = min_samples_split.max(2);
        self
    }

    pub fn max_features(mut self, max_features: Option<usize>) -> Self {
        self.max_features = max_features;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn build_node(
        &self,
        x_data: &[f64],
        y_cls: &[usize],
        indices: &[usize],
        depth: usize,
        rng: &mut StdRng,
    ) -> TreeNode {
        let majority = majority_class(indices, y_cls);
        if depth >= self.max_depth
            || indices.len() < self.min_samples_split
            || is_pure(indices, y_cls)
        {
            return TreeNode::Leaf(majority);
        }

        let mut feature_candidates: Vec<usize> = (0..self.n_features).collect();
        if let Some(mf) = self.max_features {
            if mf < self.n_features {
                feature_candidates.shuffle(rng);
                feature_candidates.truncate(mf.max(1));
            }
        }

        let mut best_gini = f64::INFINITY;
        let mut best_split: Option<(usize, f64, Vec<usize>, Vec<usize>)> = None;

        for &f in &feature_candidates {
            let mut vals: Vec<f64> = indices
                .iter()
                .map(|&r| x_data[r * self.n_features + f])
                .collect();
            vals.sort_by(f64::total_cmp);
            vals.dedup();

            for w in vals.windows(2) {
                let thresh = 0.5 * (w[0] + w[1]);
                let mut left_idx = Vec::new();
                let mut right_idx = Vec::new();
                for &r in indices {
                    if x_data[r * self.n_features + f] <= thresh {
                        left_idx.push(r);
                    } else {
                        right_idx.push(r);
                    }
                }
                if left_idx.is_empty() || right_idx.is_empty() {
                    continue;
                }
                let n = indices.len() as f64;
                let gini = ((left_idx.len() as f64) / n) * gini_impurity(&left_idx, y_cls)
                    + ((right_idx.len() as f64) / n) * gini_impurity(&right_idx, y_cls);

                if gini < best_gini {
                    best_gini = gini;
                    best_split = Some((f, thresh, left_idx, right_idx));
                }
            }
        }

        match best_split {
            Some((feature, threshold, left_idx, right_idx)) => TreeNode::Split {
                feature,
                threshold,
                left: Box::new(self.build_node(x_data, y_cls, &left_idx, depth + 1, rng)),
                right: Box::new(self.build_node(x_data, y_cls, &right_idx, depth + 1, rng)),
            },
            None => TreeNode::Leaf(majority),
        }
    }
}

fn predict_node(node: &TreeNode, row: &[f64]) -> usize {
    match node {
        TreeNode::Leaf(cls) => *cls,
        TreeNode::Split {
            feature,
            threshold,
            left,
            right,
        } => {
            if row[*feature] <= *threshold {
                predict_node(left, row)
            } else {
                predict_node(right, row)
            }
        }
    }
}

fn gini_impurity(indices: &[usize], y_cls: &[usize]) -> f64 {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &idx in indices {
        *counts.entry(y_cls[idx]).or_insert(0) += 1;
    }
    let n = indices.len() as f64;
    let sum_sq: f64 = counts
        .values()
        .map(|&c| {
            let p = (c as f64) / n;
            p * p
        })
        .sum();
    1.0 - sum_sq
}

fn is_pure(indices: &[usize], y_cls: &[usize]) -> bool {
    let first = y_cls[indices[0]];
    indices.iter().all(|&idx| y_cls[idx] == first)
}

fn majority_class(indices: &[usize], y_cls: &[usize]) -> usize {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &idx in indices {
        *counts.entry(y_cls[idx]).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(cls, _)| cls)
        .unwrap_or(0)
}

impl Classifier for DecisionTreeClassifier {
    fn fit(&mut self, x: &Tensor, y: &Tensor) -> Result<()> {
        let (n, d) = check_xy(x, y)?;
        self.n_features = d;
        let y_cls: Vec<usize> = y.as_slice().iter().map(|&v| v as usize).collect();
        let indices: Vec<usize> = (0..n).collect();
        let mut rng = StdRng::seed_from_u64(self.seed);
        self.root = Some(self.build_node(x.as_slice(), &y_cls, &indices, 0, &mut rng));
        Ok(())
    }

    fn predict(&self, x: &Tensor) -> Result<Vec<usize>> {
        let Some(root) = &self.root else {
            return Err(Error::InvalidConfig(
                "DecisionTreeClassifier is not fitted".into(),
            ));
        };
        let (n, d) = check_2d(x)?;
        if d != self.n_features {
            return Err(Error::ShapeMismatch {
                expected: vec![n, self.n_features],
                got: vec![n, d],
            });
        }
        let data = x.as_slice();
        Ok((0..n)
            .map(|r| predict_node(root, &data[r * d..(r + 1) * d]))
            .collect())
    }
}

#[derive(Debug, Clone)]
pub struct RandomForestClassifier {
    pub n_trees: usize,
    pub max_depth: usize,
    pub seed: u64,
    trees: Vec<DecisionTreeClassifier>,
    n_features: usize,
}

impl RandomForestClassifier {
    pub fn new(n_trees: usize) -> Self {
        Self {
            n_trees: n_trees.max(1),
            max_depth: 10,
            seed: 42,
            trees: Vec::new(),
            n_features: 0,
        }
    }

    pub fn max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth.max(1);
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

impl Classifier for RandomForestClassifier {
    fn fit(&mut self, x: &Tensor, y: &Tensor) -> Result<()> {
        let (n, d) = check_xy(x, y)?;
        self.n_features = d;
        let max_feat = ((d as f64).sqrt().round() as usize).max(1);
        let mut rng = StdRng::seed_from_u64(self.seed);

        let x_data = x.as_slice();
        let y_data = y.as_slice();
        let mut trees = Vec::with_capacity(self.n_trees);

        for t in 0..self.n_trees {
            let mut bx = Vec::with_capacity(n * d);
            let mut by = Vec::with_capacity(n);
            for _ in 0..n {
                let row_idx = rng.gen_range(0..n);
                bx.extend_from_slice(&x_data[row_idx * d..(row_idx + 1) * d]);
                by.push(y_data[row_idx]);
            }
            let x_boot = Tensor::from_vec(bx, &[n, d])?.on(x.device())?;
            let y_boot = Tensor::from_vec(by, &[n, 1])?.on(y.device())?;

            let mut tree = DecisionTreeClassifier::new()
                .max_depth(self.max_depth)
                .max_features(Some(max_feat))
                .seed(self.seed.wrapping_add((t as u64) + 1));
            tree.fit(&x_boot, &y_boot)?;
            trees.push(tree);
        }

        self.trees = trees;
        Ok(())
    }

    fn predict(&self, x: &Tensor) -> Result<Vec<usize>> {
        if self.trees.is_empty() {
            return Err(Error::InvalidConfig(
                "RandomForestClassifier is not fitted".into(),
            ));
        }
        let (n, d) = check_2d(x)?;
        if d != self.n_features {
            return Err(Error::ShapeMismatch {
                expected: vec![n, self.n_features],
                got: vec![n, d],
            });
        }
        let all_preds: Vec<Vec<usize>> = self
            .trees
            .iter()
            .map(|tree| tree.predict(x))
            .collect::<Result<_>>()?;

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut counts: HashMap<usize, usize> = HashMap::new();
            for tree_preds in &all_preds {
                *counts.entry(tree_preds[i]).or_insert(0) += 1;
            }
            let best = counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(cls, _)| cls)
                .unwrap_or(0);
            out.push(best);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Device;

    #[test]
    fn decision_tree_and_random_forest_xor_like() {
        let x = Tensor::from_vec(
            vec![
                0.0, 0.0, 0.1, 0.1, 0.0, 1.0, 0.1, 0.9, 1.0, 0.0, 0.9, 0.1, 1.0, 1.0, 0.9, 0.9,
            ],
            &[8, 2],
        )
        .unwrap()
        .on(Device::Cpu)
        .unwrap();
        let y = Tensor::from_vec(vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], &[8, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut dt = DecisionTreeClassifier::new().max_depth(6);
        dt.fit(&x, &y).unwrap();
        assert_eq!(dt.score(&x, &y).unwrap(), 1.0);

        let mut rf = RandomForestClassifier::new(15).max_depth(6).seed(123);
        rf.fit(&x, &y).unwrap();
        assert!(rf.score(&x, &y).unwrap() >= 0.875);
    }
}
