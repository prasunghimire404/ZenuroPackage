# `zenuro-metrics`

**Path:** [`Zenuro/crates/zenuro-metrics`](../Zenuro/crates/zenuro-metrics)

`zenuro-metrics` provides classification and regression evaluation metrics returning explicit `zenuro_core::Result` errors on empty or mismatched inputs.

## Dependencies

- `zenuro-core`, `zenuro-tensor`

---

## Modules & Exports

- `classification` -> `accuracy`, `precision`, `recall`, `f1_score`, `confusion_matrix`, `roc_auc`
- `regression` -> `mae`, `mse`, `rmse`, `r2_score`
- crate root -> re-exports all functions above

---

## API Reference

### Classification

| Function | Signature | Description |
| --- | --- | --- |
| `accuracy` | `(y_true: &[usize], y_pred: &[usize]) -> Result<f64>` | Fraction of exact class matches. |
| `precision` | `(y_true: &[usize], y_pred: &[usize], positive_class: usize) -> Result<f64>` | $\frac{\text{TP}}{\text{TP} + \text{FP}}$ (`0.0` if $\text{TP}+\text{FP}=0$). |
| `recall` | `(y_true: &[usize], y_pred: &[usize], positive_class: usize) -> Result<f64>` | $\frac{\text{TP}}{\text{TP} + \text{FN}}$ (`0.0` if $\text{TP}+\text{FN}=0$). |
| `f1_score` | `(y_true: &[usize], y_pred: &[usize], positive_class: usize) -> Result<f64>` | Harmonic mean of precision and recall. |
| `confusion_matrix` | `(y_true: &[usize], y_pred: &[usize], num_classes: usize) -> Result<Vec<Vec<usize>>>` | `cm[true][pred]` count matrix. |
| `roc_auc` | `(y_true: &[usize], y_scores: &[f64]) -> Result<f64>` | Trapezoidal binary ROC-AUC over predicted scores. |

### Regression

| Function | Signature | Description |
| --- | --- | --- |
| `mae` | `(y_true: &[f64], y_pred: &[f64]) -> Result<f64>` | Mean absolute error. |
| `mse` | `(y_true: &[f64], y_pred: &[f64]) -> Result<f64>` | Mean squared error. |
| `rmse` | `(y_true: &[f64], y_pred: &[f64]) -> Result<f64>` | Root mean squared error. |
| `r2_score` | `(y_true: &[f64], y_pred: &[f64]) -> Result<f64>` | Coefficient of determination $R^2$. |

---

## Usage Example

```rust
use zenuro_core::Result;
use zenuro_metrics::{accuracy, confusion_matrix, f1_score, r2_score, rmse};

fn main() -> Result<()> {
    let y_true = [1, 0, 1, 1, 0, 0];
    let y_pred = [1, 0, 1, 0, 0, 1];
    println!("acc={:.3}, f1={:.3}", accuracy(&y_true, &y_pred)?, f1_score(&y_true, &y_pred, 1)?);
    println!("cm={:?}", confusion_matrix(&y_true, &y_pred, 2)?);

    let r_true = [3.0, -0.5, 2.0, 7.0];
    let r_pred = [2.5, 0.0, 2.0, 8.0];
    println!("rmse={:.4}, r2={:.4}", rmse(&r_true, &r_pred)?, r2_score(&r_true, &r_pred)?);
    Ok(())
}
```
