use crate::traits::{check_2d, check_xy, Classifier, Regressor};
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone, Copy)]
pub enum LinearSolver {
    ClosedForm { ridge: f64 },
    GradientDescent { lr: f64, epochs: usize },
}

#[derive(Debug, Clone)]
pub struct LinearRegression {
    pub solver: LinearSolver,
    pub weights: Vec<f64>,
    pub bias: f64,
    pub fitted: bool,
}

impl Default for LinearRegression {
    fn default() -> Self {
        Self::new(LinearSolver::ClosedForm { ridge: 1e-10 })
    }
}

impl LinearRegression {
    pub fn new(solver: LinearSolver) -> Self {
        Self {
            solver,
            weights: Vec::new(),
            bias: 0.0,
            fitted: false,
        }
    }
}

impl Regressor for LinearRegression {
    fn fit(&mut self, x: &Tensor, y: &Tensor) -> Result<()> {
        let (n, d) = check_xy(x, y)?;
        let x_data = x.as_slice();
        let y_data = y.as_slice();

        match self.solver {
            LinearSolver::ClosedForm { ridge } => {
                // Augmented design matrix [x | 1.0] of shape n x (d + 1)
                let p = d + 1;
                let mut ata = vec![0.0; p * p];
                let mut aty = vec![0.0; p];

                for r in 0..n {
                    let row = &x_data[r * d..(r + 1) * d];
                    for i in 0..p {
                        let xi = if i < d { row[i] } else { 1.0 };
                        aty[i] += xi * y_data[r];
                        for j in 0..p {
                            let xj = if j < d { row[j] } else { 1.0 };
                            ata[i * p + j] += xi * xj;
                        }
                    }
                }
                for i in 0..d {
                    ata[i * p + i] += ridge;
                }
                let sol = solve_linear_system(ata, aty, p)?;
                self.weights = sol[..d].to_vec();
                self.bias = sol[d];
            }
            LinearSolver::GradientDescent { lr, epochs } => {
                let mut w = vec![0.0; d];
                let mut b = 0.0;
                for _ in 0..epochs {
                    let mut dw = vec![0.0; d];
                    let mut db = 0.0;
                    for r in 0..n {
                        let row = &x_data[r * d..(r + 1) * d];
                        let pred: f64 = row
                            .iter()
                            .zip(w.iter())
                            .map(|(xi, wi)| xi * wi)
                            .sum::<f64>()
                            + b;
                        let err = pred - y_data[r];
                        for j in 0..d {
                            dw[j] += (2.0 / (n as f64)) * err * row[j];
                        }
                        db += (2.0 / (n as f64)) * err;
                    }
                    for j in 0..d {
                        w[j] -= lr * dw[j];
                    }
                    b -= lr * db;
                }
                self.weights = w;
                self.bias = b;
            }
        }

        self.fitted = true;
        Ok(())
    }

    fn predict(&self, x: &Tensor) -> Result<Tensor> {
        if !self.fitted {
            return Err(Error::InvalidConfig(
                "LinearRegression is not fitted".into(),
            ));
        }
        let (n, d) = check_2d(x)?;
        if d != self.weights.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![n, self.weights.len()],
                got: vec![n, d],
            });
        }
        let data = x.as_slice();
        let mut out = Vec::with_capacity(n);
        for r in 0..n {
            let row = &data[r * d..(r + 1) * d];
            let pred: f64 = row
                .iter()
                .zip(self.weights.iter())
                .map(|(xi, wi)| xi * wi)
                .sum::<f64>()
                + self.bias;
            out.push(pred);
        }
        Tensor::from_vec(out, &[n, 1])?.on(x.device())
    }
}

fn solve_linear_system(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Result<Vec<f64>> {
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-14 {
            return Err(Error::NumericalError(
                "singular matrix in linear regression closed form".into(),
            ));
        }
        if pivot_row != col {
            for j in col..n {
                a.swap(col * n + j, pivot_row * n + j);
            }
            b.swap(col, pivot_row);
        }

        let pivot = a[col * n + col];
        for r in (col + 1)..n {
            let factor = a[r * n + col] / pivot;
            for j in col..n {
                a[r * n + j] -= factor * a[col * n + j];
            }
            b[r] -= factor * b[col];
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        x[i] = sum / a[i * n + i];
    }
    Ok(x)
}

#[derive(Debug, Clone)]
pub struct LogisticRegression {
    pub lr: f64,
    pub epochs: usize,
    pub l2: f64,
    pub weights: Vec<Vec<f64>>,
    pub bias: Vec<f64>,
    pub num_classes: usize,
    pub fitted: bool,
}

impl LogisticRegression {
    pub fn new(lr: f64, epochs: usize) -> Self {
        Self {
            lr,
            epochs,
            l2: 0.0,
            weights: Vec::new(),
            bias: Vec::new(),
            num_classes: 0,
            fitted: false,
        }
    }

    pub fn l2(mut self, l2: f64) -> Self {
        self.l2 = l2;
        self
    }
}

impl Classifier for LogisticRegression {
    fn fit(&mut self, x: &Tensor, y: &Tensor) -> Result<()> {
        let (n, d) = check_xy(x, y)?;
        let y_cls: Vec<usize> = y.as_slice().iter().map(|&v| v as usize).collect();
        let num_classes = y_cls.iter().copied().max().unwrap_or(0) + 1;
        if num_classes < 2 {
            return Err(Error::InvalidConfig(
                "LogisticRegression requires at least 2 classes".into(),
            ));
        }

        let x_data = x.as_slice();
        let mut w = vec![vec![0.0; d]; num_classes];
        let mut b = vec![0.0; num_classes];

        for _ in 0..self.epochs {
            let mut dw = vec![vec![0.0; d]; num_classes];
            let mut db = vec![0.0; num_classes];

            for r in 0..n {
                let row = &x_data[r * d..(r + 1) * d];
                let mut logits = vec![0.0; num_classes];
                let mut max_l = f64::NEG_INFINITY;
                for c in 0..num_classes {
                    let s: f64 = row
                        .iter()
                        .zip(w[c].iter())
                        .map(|(xi, wi)| xi * wi)
                        .sum::<f64>()
                        + b[c];
                    logits[c] = s;
                    max_l = max_l.max(s);
                }
                let mut exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                for e in &mut exps {
                    *e /= sum_e;
                }

                for c in 0..num_classes {
                    let target = if y_cls[r] == c { 1.0 } else { 0.0 };
                    let diff = (exps[c] - target) / (n as f64);
                    db[c] += diff;
                    for j in 0..d {
                        dw[c][j] += diff * row[j];
                    }
                }
            }

            for c in 0..num_classes {
                b[c] -= self.lr * db[c];
                for j in 0..d {
                    w[c][j] -= self.lr * (dw[c][j] + self.l2 * w[c][j]);
                }
            }
        }

        self.weights = w;
        self.bias = b;
        self.num_classes = num_classes;
        self.fitted = true;
        Ok(())
    }

    fn predict(&self, x: &Tensor) -> Result<Vec<usize>> {
        if !self.fitted {
            return Err(Error::InvalidConfig(
                "LogisticRegression is not fitted".into(),
            ));
        }
        let (n, d) = check_2d(x)?;
        if d != self.weights[0].len() {
            return Err(Error::ShapeMismatch {
                expected: vec![n, self.weights[0].len()],
                got: vec![n, d],
            });
        }
        let data = x.as_slice();
        let mut preds = Vec::with_capacity(n);
        for r in 0..n {
            let row = &data[r * d..(r + 1) * d];
            let mut best_c = 0;
            let mut best_score = f64::NEG_INFINITY;
            for c in 0..self.num_classes {
                let s: f64 = row
                    .iter()
                    .zip(self.weights[c].iter())
                    .map(|(xi, wi)| xi * wi)
                    .sum::<f64>()
                    + self.bias[c];
                if s > best_score {
                    best_score = s;
                    best_c = c;
                }
            }
            preds.push(best_c);
        }
        Ok(preds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::{Device, Tolerance};

    #[test]
    fn linear_regression_closed_form_and_gd() {
        let mut x_vals = Vec::new();
        let mut y_vals = Vec::new();
        for i in 0..20 {
            let x0 = (i as f64) * 0.2 - 2.0;
            let x1 = ((i * 3 % 7) as f64) * 0.3 - 1.0;
            x_vals.push(x0);
            x_vals.push(x1);
            y_vals.push(2.5 * x0 - 1.5 * x1 + 4.0);
        }
        let x = Tensor::from_vec(x_vals, &[20, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y = Tensor::from_vec(y_vals, &[20, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut lr_cf = LinearRegression::default();
        lr_cf.fit(&x, &y).unwrap();
        assert!(Tolerance::F32_DEFAULT.is_close(lr_cf.weights[0], 2.5));
        assert!(Tolerance::F32_DEFAULT.is_close(lr_cf.weights[1], -1.5));
        assert!(Tolerance::F32_DEFAULT.is_close(lr_cf.bias, 4.0));
        assert!(lr_cf.score(&x, &y).unwrap() > 0.9999);

        let mut lr_gd = LinearRegression::new(LinearSolver::GradientDescent {
            lr: 0.1,
            epochs: 400,
        });
        lr_gd.fit(&x, &y).unwrap();
        assert!(lr_gd.score(&x, &y).unwrap() > 0.999);
    }

    #[test]
    fn logistic_regression_classifies() {
        let x = Tensor::from_vec(vec![-2.0, -2.0, -1.5, -1.0, 1.5, 1.0, 2.0, 2.0], &[4, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y = Tensor::from_vec(vec![0.0, 0.0, 1.0, 1.0], &[4, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut clf = LogisticRegression::new(0.2, 200);
        clf.fit(&x, &y).unwrap();
        assert_eq!(clf.predict(&x).unwrap(), vec![0, 0, 1, 1]);
        assert!((clf.score(&x, &y).unwrap() - 1.0).abs() < 1e-12);
    }
}
