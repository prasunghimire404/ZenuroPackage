# Zenuro CLI

`zenuro-cli` is an optional command-line app for training, evaluating, predicting, registering, exporting, and serving Zenuro models. It is separate from the published library workspace.

Install the CLI from the repository root:

```sh title="terminal"
cargo install --path apps/zenuro-cli
zenuro --help
```

Run it directly without installing:

```sh title="terminal"
cargo run --manifest-path apps/zenuro-cli/Cargo.toml --example config_template > /tmp/zenuro-xor.json
cargo run --manifest-path apps/zenuro-cli/Cargo.toml -- train --config /tmp/zenuro-xor.json
cargo run --manifest-path apps/zenuro-cli/Cargo.toml -- eval --config /tmp/zenuro-xor.json --checkpoint checkpoints/xor-demo
```

Make predictions by passing JSON input rows whose width matches `input_dim`:

```sh title="terminal"
printf '[[0, 0], [0, 1], [1, 0], [1, 1]]\n' > /tmp/zenuro-input.json
cargo run --manifest-path apps/zenuro-cli/Cargo.toml -- predict --checkpoint checkpoints/xor-demo --input /tmp/zenuro-input.json
```

Training outputs checkpoints under `checkpoints/` and metrics under `runs/`. See the [package guide](../../docs/packages.md#cli) for installation and this repository’s docs for command details.
