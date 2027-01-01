# ADR 003: Tabular Data Engine (`csv` + `arrow`/`parquet` vs `polars`)

## Decision
Implement `zenuro-data` with a lightweight, Zenuro-owned `DataFrame` backed by `csv` and `parquet` (`arrow-array` / `arrow-schema`), instead of depending directly on `polars`.

## Rationale
- `polars` pulls ~200+ transitive crates (query planner, expression engine, SIMD kernels), adding multi-minute compile times and frequent breaking API changes.
- Zenuro's `DataFrame` exposes `from_csv`, `from_parquet`, `to_parquet`, `to_tensor`, `to_xy`, and `DatasetProvenance` while keeping the public API independent of any external DataFrame engine.
- If lazy out-of-core query execution is needed later, `polars` can be swapped behind `zenuro-data`'s API without breaking downstream crates.
