# `zenuro-math`

**Path:** [`Zenuro/crates/zenuro-math`](../Zenuro/crates/zenuro-math)

`zenuro-math` provides `Vector` and `Matrix` types along with low-level row-major slice primitives (`dot`, `axpy`, `norm_l1`, `norm_l2`, `transpose`, `matmul`, `matvec`), returning explicit `zenuro_core::Result` errors on dimension mismatches or singular matrices.

## Dependencies

- `zenuro-core` — provides `Error`, `Result<T>`, and `Tolerance`.
- `proptest` (dev) — property-based algebraic identity tests.

---

## Modules & Exports

- `vector` -> `Vector`, `axpy`, `dot`, `norm_l1`, `norm_l2`
- `matrix` -> `Matrix`, `matmul`, `matvec`, `transpose`

```rust
use zenuro_math::{axpy, dot, matmul, matvec, norm_l1, norm_l2, transpose, Matrix, Vector};
```

---

## API Reference

### `Vector`

- **Constructors:** `Vector::new(Vec<f64>)`, `Vector::from_slice(&[f64])`, `Vector::zeros(len)`, `Vector::ones(len)`
- **Access:** `len()`, `is_empty()`, `as_slice()`, `into_vec()`, `get(index)`
- **Operations:** `add(&other)`, `sub(&other)`, `scale(alpha)`, `dot(&other)`, `norm_l1()`, `norm()`

### `Matrix`

- **Constructors:** `Matrix::new(data, rows, cols)`, `Matrix::from_slice(data, rows, cols)`, `Matrix::zeros(rows, cols)`, `Matrix::ones(rows, cols)`, `Matrix::identity(n)`
- **Access:** `rows()`, `cols()`, `shape()`, `as_slice()`, `get(row, col)`, `set(row, col, val)`
- **Operations:** `add(&other)`, `sub(&other)`, `scale(alpha)`, `transpose()`, `matmul(&other)`, `matvec(&x)`
- **Linear Systems & Inversion:**
  - `solve(&self, b: &Vector) -> Result<Vector>` — Gaussian elimination with partial pivoting; errors on non-square or singular matrices.
  - `inverse(&self) -> Result<Matrix>` — Gauss-Jordan elimination with partial pivoting; errors on non-square or singular matrices.

### Low-Level Slice Functions

- Vector: `dot(a, b)`, `norm_l1(x)`, `norm_l2(x)`, `axpy(alpha, x, y)`
- Matrix: `transpose(a, rows, cols)`, `matmul(a, b, m, k, n)`, `matvec(a, x, rows, cols)`

---

## Usage Example

```rust
use zenuro_core::{Result, Tolerance};
use zenuro_math::{Matrix, Vector};

fn main() -> Result<()> {
    let a = Matrix::from_slice(&[4.0, 7.0, 2.0, 6.0], 2, 2)?;
    let b = Vector::from_slice(&[1.0, 2.0]);

    let x = a.solve(&b)?;
    let inv = a.inverse()?;
    let prod = a.matmul(&inv)?;

    assert!(Tolerance::F64_DEFAULT.is_close(prod.get(0, 0)?, 1.0));
    assert!(Tolerance::F64_DEFAULT.is_close(x.get(0)?, -0.8));
    Ok(())
}
```
