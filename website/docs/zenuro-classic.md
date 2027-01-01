# `zenuro-classic`

**Path:** [`Zenuro/crates/zenuro-classic`](../Zenuro/crates/zenuro-classic)

`zenuro-classic` provides classical machine learning algorithms with a unified `fit`, `predict`, and `score` API, along with k-fold cross-validation.

## Dependencies

- `zenuro-core`, `zenuro-tensor`, `zenuro-metrics`, `rand`

---

## Modules & Exports

- `traits` -> `Regressor`, `Classifier`, `Clusterer`
- `linear` -> `LinearRegression`, `LinearSolver`, `LogisticRegression`
- `knn` -> `KNNClassifier`, `KNNRegressor`
- `kmeans` -> `KMeans`
- `tree` -> `DecisionTreeClassifier`, `RandomForestClassifier`
- `naive_bayes` -> `GaussianNB`
- `cv` -> `k_fold_cv_classifier`, `k_fold_cv_regressor`

---

## API Reference

### Traits

- `Regressor`: `fit(&mut self, x, y)`, `predict(&self, x) -> Result<Tensor>`, `score(&self, x, y) -> Result<f64>` ($R^2$)
- `Classifier`: `fit(&mut self, x, y)`, `predict(&self, x) -> Result<Vec<usize>>`, `score(&self, x, y) -> Result<f64>` (accuracy)
- `Clusterer`: `fit(&mut self, x)`, `predict(&self, x) -> Result<Vec<usize>>`, `fit_predict(&mut self, x)`

### Models & Cross-Validation

| Model | Type | Options |
| --- | --- | --- |
| `LinearRegression` | `Regressor` | `LinearSolver::ClosedForm { ridge }` or `GradientDescent { lr, epochs }` |
| `LogisticRegression` | `Classifier` | Softmax regression with `.l2(lambda)` |
| `KNNClassifier` / `KNNRegressor` | `Classifier` / `Regressor` | `KNNClassifier::new(k)`, `KNNRegressor::new(k)` |
| `KMeans` | `Clusterer` | `KMeans::new(k).max_iter(n).seed(s)` |
| `DecisionTreeClassifier` | `Classifier` | `.max_depth(d).min_samples_split(m)` (Gini impurity) |
| `RandomForestClassifier` | `Classifier` | `RandomForestClassifier::new(n_trees).max_depth(d).seed(s)` |
| `GaussianNB` | `Classifier` | `.var_smoothing(eps)` |
| `k_fold_cv_classifier` / `k_fold_cv_regressor` | Cross-validation | Returns per-fold scores across `k` folds |

---

## Usage Example

Run the end-to-end CSV -> Preprocess -> Train -> Evaluate example:

```bash
cargo run -p zenuro-classic --example csv_end_to_end
```
