# `zenuro` umbrella package

The `zenuro` package is the convenient entry point for applications that want one dependency and a prelude. It re-exports the lower-level Zenuro crates behind feature flags and provides the `tensor(data, shape)` helper.

```rust
use zenuro::prelude::*;

fn main() -> Result<()> {
    let x = tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    println!("{}", x.sum_all());
    Ok(())
}
```

`default` enables `full`. For smaller builds, disable defaults and choose features such as `nn`, `classic`, `data`, `transformer`, `io`, or `prod`. See the [crate manifest](../../crates/zenuro/Cargo.toml) for the full feature map.

Run examples with `cargo run -p zenuro --example xor`. The examples under `crates/zenuro/examples/` cover XOR, regression, tabular classification, character language modeling, and transformers.
