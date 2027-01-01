# `zenuro-data`

**Path:** [`Zenuro/crates/zenuro-data`](../Zenuro/crates/zenuro-data)

`zenuro-data` is Zenuro's multi-format data ingestion crate. Following [`Research/datatype-reader.md`](../Research/datatype-reader.md), it separates byte sources, safety bounds, neutral decoded structures, tensor transforms, and dataset/loader iteration:

```text
Dataset / IterableDataset / DataLoader  (index, shuffle, batch, stream)
        |
Transform / decoded-to-Tensor           (array, image, audio, graph, table)
        |
FormatReader + FormatRegistry           (CSV/TSV, npy, IDX, text, safetensors, jsonl, WAV, BMP/PPM, edges, Parquet)
        |
DataSource + Limits                     (File / Bytes, pre-allocation header/dimension/byte caps)
```

See [ADR 003: Tabular Data Engine](./decisions/003-data-engine.md) for the `csv` + `arrow`/`parquet` tabular baseline.

---

## Feature Flags & Dependencies

| Crate / Feature | Purpose | Notes |
| --- | --- | --- |
| Core (always enabled) | `error`, `limits`, `source`, `decoded`, pure Rust readers | Zero C/native deps; uses `thiserror`, `serde`, `serde_json`, `zenuro-core` |
| `tensor` (default) | `DataFrame` tensor packing, `Dataset`, `DataLoader`, `Transform`, `split` | Pulls in `zenuro-tensor` and `rand` |
| `external-csv` (default) | `DataFrame::from_csv` and `csv` crate test oracle | `csv` crate (`MIT / Apache-2.0`) |
| `external-parquet` (default) | `DataFrame` Parquet I/O and `external::ParquetReader` | `parquet`, `arrow-array`, `arrow-schema`, `bytes` (`Apache-2.0`) |
| `safetensors-oracle` (optional) | Cross-checks `SafetensorsReader` against Hugging Face `safetensors` | `safetensors` (`Apache-2.0`) |

Run with `--no-default-features` for minimal pure-Rust binary/text decoding (`npy`, `idx`, `csv`, `text`, `safetensors`, `jsonl`, `wav`, `bmp_ppm`, `edges`) without Arrow/Parquet or Tensor dependencies.

---

## Modules & Key Types

- **`error`**: `DataError` (`Io`, `Parse { format, offset, message }`, `Unsupported { format, feature }`, `ShapeMismatch`, `LimitExceeded`) and `DataResult<T>`, plus `From<DataError> for zenuro_core::Error`.
- **`limits`**: `Limits` (`max_file_bytes`, `max_header_bytes`, `max_dims`, `max_elements`, `max_alloc_bytes`) checked before allocations in every binary parser.
- **`source`**: `DataSource` (`File(PathBuf)`, `Bytes { name, data }`) with size pre-checks (`read_bytes`, `open_buf_reader`).
- **`decoded`**: Neutral decoded types decoupled from `Tensor`:
  - `Cell`, `Table`
  - `ArrayDType`, `ArrayBuffer`, `ArrayData`
  - `TensorMap` (weights + `__metadata__`)
  - `Audio` (PCM normalized `f32`)
  - `Image` (row-major `u8` pixels)
  - `Graph` (`num_nodes`, `directed`, `edges`)
  - `TextData`, `JsonRecords`, and `DecodedData`
- **`format`**: `FormatReader` trait, `FormatKind`, `detect_format` (override -> extension -> magic bytes), `FormatRegistry`, plus:
  - [`csv.rs`](../Zenuro/crates/zenuro-data/src/format/csv.rs) (`CsvReader` — RFC-4180 CSV/TSV)
  - [`npy.rs`](../Zenuro/crates/zenuro-data/src/format/npy.rs) (`NpyReader`, `encode_npy` — NumPy `.npy` v1/v2/v3)
  - [`idx.rs`](../Zenuro/crates/zenuro-data/src/format/idx.rs) (`IdxReader`, `encode_idx` — MNIST IDX big-endian arrays)
  - [`text.rs`](../Zenuro/crates/zenuro-data/src/format/text.rs) (`TextReader`)
  - [`safetensors.rs`](../Zenuro/crates/zenuro-data/src/format/safetensors.rs) (`SafetensorsReader`, `encode_safetensors` — strict bounds & overlap checks)
  - [`jsonl.rs`](../Zenuro/crates/zenuro-data/src/format/jsonl.rs) (`JsonlReader`, `JsonlStream`)
  - [`wav.rs`](../Zenuro/crates/zenuro-data/src/format/wav.rs) (`WavReader`, `encode_wav_pcm16` — 8/16/24/32-bit PCM & 32-bit float RIFF/WAVE)
  - [`bmp_ppm.rs`](../Zenuro/crates/zenuro-data/src/format/bmp_ppm.rs) (`BmpPpmReader`, `encode_ppm_p6`, `encode_bmp_24` — 24/32-bit BMP & `P2`/`P3`/`P5`/`P6` Netpbm)
  - [`edges.rs`](../Zenuro/crates/zenuro-data/src/format/edges.rs) (`EdgeListReader`)
  - [`external/parquet.rs`](../Zenuro/crates/zenuro-data/src/format/external/parquet.rs) (`ParquetReader`, behind `external-parquet`)
- **`transform`** (`tensor` feature): `Transform` trait, `ScaleOffset`, `array_to_tensor`, `image_to_tensor`, `audio_to_tensor`, `graph_to_adjacency_tensor`, `table_to_xy`.
- **`dataset`** (`tensor` feature): `Dataset`, `IterableDataset`, `TensorDataset`, `TableDataset`, `JsonlIterableDataset`, `DataLoader`, `DataLoaderIter`.
- **`dataframe`** (`tensor` + `external-csv` + `external-parquet`): `Column`, `DataFrame`, `DatasetProvenance`.
- **`split`** (`tensor` feature): `train_test_split`, `train_val_test_split`, `SplitData`.

---

## Fuzz Targets Layout (`cargo-fuzz`)

Fuzzing harnesses for the binary parsers (`npy`, `idx`, `safetensors`, `wav`, `bmp_ppm`) belong in `Zenuro/crates/zenuro-data/fuzz/fuzz_targets/`:

- `fuzz_npy.rs` -> `NpyReader::new().parse(data, &Limits::default())`
- `fuzz_idx.rs` -> `IdxReader::new().parse(data, &Limits::default())`
- `fuzz_safetensors.rs` -> `SafetensorsReader::new().parse(data, &Limits::default())`
- `fuzz_wav.rs` -> `WavReader::new().parse(data, &Limits::default())`
- `fuzz_bmp_ppm.rs` -> `BmpPpmReader::new().parse(data, &Limits::default())`

Deterministic `proptest` fuzzing of arbitrary byte sequences against all parsers already runs inside [`readers_and_oracles.rs`](../Zenuro/crates/zenuro-data/tests/readers_and_oracles.rs) (`malformed_bytes_never_panic`).

---

## Usage Example

```rust
use zenuro_core::Result;
use zenuro_data::{
    image_to_tensor, train_test_split, DataFrame, DataLoader, DataSource, DecodedData,
    FormatRegistry, Limits, ScaleOffset, TensorDataset, Transform,
};

fn main() -> Result<()> {
    let reg = FormatRegistry::with_builtins();
    let limits = Limits::default();

    // Auto-detect format (extension -> magic bytes -> override) and decode safely
    if let DecodedData::Image(img) =
        reg.read(&DataSource::from_path("image.ppm"), None, &limits)?
    {
        let tensor = ScaleOffset::unit_u8().apply(image_to_tensor(&img, false, true)?)?;
        println!("Normalized CHW image shape: {:?}", tensor.shape());
    }

    // Tabular DataFrame -> TensorDataset -> DataLoader
    let csv = "x1,x2,y\n1.0,2.0,0\n3.0,4.0,1\n5.0,6.0,1\n7.0,8.0,0\n";
    let df = DataFrame::from_csv_str(csv, "demo")?;
    let (x, y) = df.to_xy(&["x1", "x2"], "y")?;
    let (x_train, y_train, _x_test, _y_test) = train_test_split(&x, &y, 0.25, Some(42))?;

    let ds = TensorDataset::new(x_train, y_train)?;
    for batch in DataLoader::new(&ds, 2).shuffle(true).seed(42).iter() {
        let (xb, yb) = batch?;
        println!("batch shapes: {:?}, {:?}", xb.shape(), yb.shape());
    }
    Ok(())
}
```
