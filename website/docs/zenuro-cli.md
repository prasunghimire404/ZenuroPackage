# Zenuro CLI: Train and Serve Models from Rust

The optional `zenuro-cli` application builds the `zenuro` executable for training, evaluation, prediction, model registration, ONNX export, and HTTP serving. It is not a crates.io package, and the `/apps/` folder is ignored by Git; these commands work in local checkouts that contain `Zenuro/apps/zenuro-cli`.

## Start here

From the repository root, show the available commands and create the sample XOR configuration:

```sh title="terminal"
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- --help
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml --example config_template > /tmp/zenuro-xor.json
```

Train and evaluate the model:

```sh title="terminal"
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- train --config /tmp/zenuro-xor.json
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- eval --config /tmp/zenuro-xor.json --checkpoint checkpoints/xor-demo
```

The template contains a complete XOR training config. Training saves the model bundle to `checkpoints/xor-demo` and logs metrics under `runs` because those paths are set in the template.

To make predictions, provide a JSON array of numeric input rows. Each row must contain `input_dim` values:

```sh title="terminal"
printf '[[0, 0], [0, 1], [1, 0], [1, 1]]\n' > /tmp/zenuro-input.json
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- predict --checkpoint checkpoints/xor-demo --input /tmp/zenuro-input.json
```

Run a subcommand’s help with, for example:

```sh title="terminal"
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- serve --help
```

## Commands

```sh title="terminal"
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- train --config train.json
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- eval --config train.json --checkpoint checkpoints/xor
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- predict --checkpoint checkpoints/xor --input inputs.json
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- register --registry registry_dir --name xor_mlp --checkpoint checkpoints/xor --promote production
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- export --checkpoint checkpoints/xor --output model.onnx
cargo run --manifest-path Zenuro/apps/zenuro-cli/Cargo.toml -- serve --checkpoint checkpoints/xor --addr 127.0.0.1:8080 --api-key secret
```

- `train` fits an MLP from a JSON config, saves a checkpoint, and can log metrics and register a model.
- `eval` loads a checkpoint and reports sample count and mean squared error.
- `predict` reads checkpoint dimensions and returns predictions as JSON.
- `register` records a checkpoint and can promote it to `staging`, `production`, or `archived`.
- `export` writes supported MLP checkpoint weights as a binary ONNX file.
- `serve` starts the Zenuro HTTP inference server.

The config fields are `input_dim`, `hidden_dim`, `output_dim`, `epochs`, `lr`, `seed`, `model_name`, `checkpoint_dir`, `tracker_dir`, `registry_dir`, `features`, and `targets`. Feature and target rows must match the configured dimensions.
