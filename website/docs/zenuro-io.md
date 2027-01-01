# `zenuro-io`

**Path:** [`Zenuro/crates/zenuro-io`](../Zenuro/crates/zenuro-io)

`zenuro-io` implements safe, versioned model checkpoint serialization using `safetensors` (`0.4`) and `serde_json`.

---

## Features & Validation Guarantees

- **Checkpoint format (`CHECKPOINT_FORMAT_VERSION = 1`):** Combines raw tensor weights (`model.safetensors`), `CheckpointMetadata` (`format_version`, `zenuro_version`, `architecture`, `seed`, `config`, `params` with `name`, `shape`, `dtype`), and optional `config.json` bundle files.
- **Safety checks on load:**
  - Enforces `MAX_CHECKPOINT_BYTES` (512 MiB) and `MAX_HEADER_BYTES` (16 MiB) before allocating/parsing Safetensors headers.
  - Rejects truncated buffers, incompatible `format_version`, missing metadata, shape/dtype/parameter-count mismatches, and non-finite (`NaN`/`Inf`) weights.

---

## Exports

- `CheckpointMetadata`, `ParamSpec`, `LoadedCheckpoint`, `IoError`, `IoResult`
- `save_checkpoint(path, module, meta)` / `load_checkpoint_file(path)` / `load_checkpoint_bytes(bytes)`
- `load_module_from_checkpoint(path, module, device)`
- `save_bundle(dir, module, meta)` / `load_bundle(dir, module, device)`

---

## Usage Example

```rust
use zenuro_core::Device;
use zenuro_io::{load_bundle, save_bundle, CheckpointMetadata};
use zenuro_nn::{Linear, Sequential, Tanh};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Sequential::new()
        .add(Linear::with_seed(2, 4, 10)?)
        .add(Tanh)
        .add(Linear::with_seed(4, 1, 11)?);
    let meta = CheckpointMetadata::new("xor_mlp", 42, serde_json::json!({ "hidden": 4 }));
    save_bundle("checkpoints/xor", &model, &meta)?;

    let mut restored = Sequential::new()
        .add(Linear::with_seed(2, 4, 99)?)
        .add(Tanh)
        .add(Linear::with_seed(4, 1, 98)?);
    load_bundle("checkpoints/xor", &mut restored, Device::Cpu)?;
    Ok(())
}
```
