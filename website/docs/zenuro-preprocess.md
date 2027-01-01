# `zenuro-preprocess`

**Path:** [`Zenuro/crates/zenuro-preprocess`](../Zenuro/crates/zenuro-preprocess)

`zenuro-preprocess` provides scikit-learn-style feature scalers, encoders, missing-value imputers, and serializable `Pipeline` composition over 2D `Tensor` data.

## Dependencies

- `zenuro-core`, `zenuro-tensor`, `serde`, `serde_json`

---

## Modules & Exports

- `traits` -> `Transformer`
- `scalers` -> `StandardScaler`, `MinMaxScaler`
- `encoders` -> `OneHotEncoder`, `LabelEncoder`
- `imputer` -> `ImputeStrategy`, `SimpleImputer`
- `pipeline` -> `Pipeline`, `PreprocessStep`

---

## API Reference

### `Transformer` Trait

```rust
pub trait Transformer {
    fn fit(&mut self, x: &Tensor) -> Result<()>;
    fn transform(&self, x: &Tensor) -> Result<Tensor>;
    fn fit_transform(&mut self, x: &Tensor) -> Result<Tensor>;
}
```

### Components

| Component | Description |
| --- | --- |
| `StandardScaler` | Zero-mean, unit-variance scaling per feature column. |
| `MinMaxScaler::new(range)` | Scales features to `(min, max)` (default `(0.0, 1.0)`). |
| `OneHotEncoder` | Expands discrete integer-valued columns into binary one-hot columns. |
| `LabelEncoder` | Maps string labels to/from sorted integer class IDs (`fit`, `transform`, `inverse_transform`, `transform_to_tensor`). |
| `SimpleImputer::new(strategy)` | Replaces `NaN` values using `Mean`, `Median`, `MostFrequent`, or `Constant(val)`. |
| `Pipeline` | Chains `PreprocessStep` transforms sequentially and supports `to_json()` / `from_json(&str)`. |

---

## Usage Example

```rust
use zenuro_core::{Device, Result};
use zenuro_preprocess::{ImputeStrategy, Pipeline, SimpleImputer, StandardScaler, Transformer};
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1.0, 10.0, f64::NAN, 20.0, 3.0, 30.0], &[3, 2])?.on(Device::Cpu)?;
    let mut pipe = Pipeline::new()
        .add(SimpleImputer::new(ImputeStrategy::Mean))
        .add(StandardScaler::new());

    let scaled = pipe.fit_transform(&x)?;
    let saved_state = pipe.to_json()?;
    let restored = Pipeline::from_json(&saved_state)?;
    assert_eq!(restored.transform(&x)?.shape(), scaled.shape());
    Ok(())
}
```
