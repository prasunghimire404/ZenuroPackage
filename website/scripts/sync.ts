import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import sharp from 'sharp';

const from = join(import.meta.dir, '../docs');
const to = join(import.meta.dir, '../content/docs');
const blob = 'https://github.com/prasunghimire404/Zenuro/blob/main/';

// Logo: one SVG in ../assets becomes the favicon, navbar logo and PNG sizes
const logo = join(import.meta.dir, '../assets/zenuron-logo.svg');
const web = join(import.meta.dir, '..');
mkdirSync(join(web, 'public/icons'), { recursive: true });
const svg = readFileSync(logo);
const appIcon = readFileSync(join(web, 'assets/zenuron-appicon-Dark.svg'));
writeFileSync(join(web, 'public/logo.svg'), svg);
writeFileSync(join(web, 'app/icon.svg'), appIcon);
for (const size of [32, 192, 512]) {
  await sharp(appIcon).resize(size, size).png().toFile(join(web, `public/icons/logo-${size}.png`));
}
await sharp(appIcon).resize(180, 180).png().toFile(join(web, 'app/apple-icon.png'));

rmSync(to, { recursive: true, force: true });

function write(path: string, text: string) {
  mkdirSync(dirname(join(to, path)), { recursive: true });
  writeFileSync(join(to, path), text);
}
const page = (title: string, body: string, description?: string) => '---\ntitle: ' + JSON.stringify(title) + '\n' + (description ? 'description: ' + JSON.stringify(description) + '\n' : '') + '---\n\n' + body;

const descriptions: Record<string, string> = {
  'index': 'Install Zenuro, a modular Rust machine learning framework, from crates.io or GitHub and start using tensors, models, and inference.',
  'README.md': 'Explore Zenuro, a modular Rust machine learning framework for tensors, autograd, neural networks, GPU compute, data pipelines, and inference.',
  'architecture.md': 'Explore how Zenuro’s Rust machine learning crates fit together, from numerical foundations and tensors through training, inference, and serving.',
  'benchmarks.md': 'Review Zenuro performance benchmarks for tensor operations, CPU and GPU compute, data loading, inference, and quantization.',
  'environment.md': 'Check Zenuro’s supported platforms, Rust toolchain requirements, and development environment for CPU and GPU workloads.',
  'journal.md': 'Follow Zenuro development milestones, new framework capabilities, performance work, and validation progress.',
  'tech-stack.md': 'See the Rust libraries and tools used by Zenuro for machine learning, GPU compute, data processing, model serving, and documentation.',
  'design/numerics.md': 'Learn how Zenuro defines tensor layout, data types, numerical tolerances, and CPU and GPU computation semantics.',
  'decisions/000-naming.md': 'Read the project decision for the Zenuro umbrella crate and its focused zenuro-* Rust packages.',
  'decisions/001-numerics.md': 'Understand Zenuro’s row-major tensor layout and floating-point tolerance policy for reliable Rust machine learning.',
  'decisions/002-autograd-design.md': 'Learn why Zenuro uses a dynamic reverse-mode computation graph for automatic differentiation in Rust.',
  'decisions/003-data-engine.md': 'Review the design choices behind Zenuro’s lightweight Rust DataFrame and CSV and Parquet data engine.',
  'decisions/004-tokenizer-bpe.md': 'See how Zenuro combines character, byte, and BPE tokenization while keeping BPE support portable in Rust.',
  'decisions/005-gpu-backend.md': 'Learn how Zenuro uses a CPU reference backend and portable wgpu WGSL kernels for GPU compute.',
  'decisions/006-onnx-runtime.md': 'Compare Zenuro’s pure-Rust ONNX inference approach with external Rust and native ONNX runtimes.',
  'zenuro.md': 'Install Zenuro’s umbrella Rust crate for tensors, autograd, neural networks, training, data tools, and inference from one package.',
  'zenuro-autograd.md': 'Add reverse-mode automatic differentiation to Rust tensors with Zenuro autograd, gradient accumulation, no-grad mode, and gradient checking.',
  'zenuro-classic.md': 'Build classical machine learning workflows in Rust with Zenuro fit, prediction, scoring, and cross-validation APIs.',
  'zenuro-cli.md': 'Train, evaluate, predict, register, export, and serve Zenuro models from the Rust command-line interface.',
  'zenuro-core.md': 'Use Zenuro’s shared Rust error types, data types, compute devices, numerical tolerances, and run configuration.',
  'zenuro-data.md': 'Load and prepare CSV, Parquet, and other data formats with Zenuro Rust datasets, data loaders, and ingestion tools.',
  'zenuro-dist.md': 'Run single-node data-parallel training in Rust with worker shards and weighted gradient averaging in Zenuro.',
  'zenuro-gpu.md': 'Use Zenuro CPU and wgpu backends for portable GPU compute and WGSL operations in Rust machine learning workloads.',
  'zenuro-infer.md': 'Run batched model predictions from validated checkpoints and supported ONNX graphs with Zenuro Rust inference.',
  'zenuro-io.md': 'Save and load versioned Zenuro model checkpoints using Safetensors, JSON metadata, and validation checks.',
  'zenuro-loss.md': 'Use differentiable loss functions for Rust machine learning models with Zenuro tensors and automatic differentiation.',
  'zenuro-math.md': 'Use Rust vector and matrix operations for dot products, matrix multiplication, transposes, and linear solves in Zenuro.',
  'zenuro-metrics.md': 'Evaluate Rust machine learning models with Zenuro classification and regression metrics, including accuracy, F1, and RMSE.',
  'zenuro-monitor.md': 'Monitor Rust model services with structured tracing, Prometheus metrics, latency percentiles, and input drift detection.',
  'zenuro-nlp.md': 'Build padded text batches and autoregressive text generation pipelines with Zenuro Rust tokenizers and transformers.',
  'zenuro-nn.md': 'Build Rust neural networks with Zenuro layers, activation functions, initializers, and sequential models.',
  'zenuro-optim.md': 'Train Zenuro models with Rust gradient optimizers, gradient clipping, and learning-rate schedulers.',
  'zenuro-plot.md': 'Create SVG loss curves, metric charts, confusion matrices, ROC curves, and histograms with Zenuro in Rust.',
  'zenuro-preprocess.md': 'Scale, encode, impute, and compose tabular feature pipelines with Zenuro preprocessing tools for Rust tensors.',
  'zenuro-quant.md': 'Quantize Zenuro model weights to int8 and int4, measure quantization error, and run quantized linear layers in Rust.',
  'zenuro-registry.md': 'Version machine learning models with Zenuro’s Rust registry, checkpoint integrity checks, lineage, and lifecycle stages.',
  'zenuro-serve.md': 'Serve Rust model predictions over HTTP with Zenuro batching, authentication, timeouts, health checks, and metrics.',
  'zenuro-stats.md': 'Calculate descriptive statistics, correlations, probability distributions, and hypothesis tests with Zenuro in Rust.',
  'zenuro-tensor.md': 'Use N-dimensional Rust tensors with broadcasting, indexing, reductions, matrix operations, and CPU or GPU device support.',
  'zenuro-tokenizer.md': 'Tokenize text in Rust with Zenuro character, byte, and BPE tokenizers behind a shared API.',
  'zenuro-track.md': 'Track Rust machine learning experiments with Zenuro run configurations, metrics, seeds, and artifacts.',
  'zenuro-train.md': 'Train neural networks in Rust with Zenuro mini-batches, validation, early stopping, and prediction APIs.',
  'zenuro-transformer.md': 'Build Rust transformer models with attention, positional encoding, transformer blocks, language models, and token sampling.',
  'zenuro-vision.md': 'Load images and build differentiable convolution, pooling, and batch normalization layers with Zenuro Rust vision tools.',
};

for (const path of readdirSync(from, { recursive: true }) as string[]) {
  if (!path.endsWith('.md')) continue;
  let text = readFileSync(join(from, path), 'utf8').replace(/\r\n/g, '\n');
  const title = path === 'zenuro.md' ? 'zenuro' : text.match(/^# (.+)$/m)?.[1].replace(/[\[\]`]/g, '') ?? basename(path, '.md');
  text = text
    .replace(/^# .+$/m, '')
    .replace(/\]\((?:\.\.\/)+(Zenuro|Research)\//g, '](' + blob + '$1/')
    .replace(/\]\((?![a-z]+:|#|\.|\/)/g, '](./')
    .replace(/^```(sh|bash|shell)[ \t]*$/gm, '```$1 title="terminal"')
    // File names: a first-line "// path.rs" comment wins, otherwise a sensible default.
    // Fences that already have title="..." or tab="..." are left alone.
    .replace(/^```(rust|rs|toml|wgsl)[ \t]*\n([\s\S]*?)^```[ \t]*$/gm, (_, lang: string, code: string) => {
      const named = code.match(/^(?:\/\/|#) *([\w./-]+\.(?:rs|toml|wgsl))[ \t]*\n/);
      const pkg = basename(path, '.md');
      const isPackage = pkg === 'zenuro' || pkg.startsWith('zenuro-');
      // On package pages, type and function listings ("pub ...", "#[...]") are not examples
      if (!named && isPackage && /^rs|^rust/.test(lang) && /^\s*(pub\b|#\[)/.test(code)) return '```' + lang + '\n' + code + '```';
      const fallback = lang === 'toml' ? (/^\[(package|workspace|dependencies)/m.test(code) ? 'Cargo.toml' : 'config.toml')
        : lang === 'wgsl' ? 'shader.wgsl'
        : isPackage ? pkg + '-example.rs'
        : /fn main\s*\(/.test(code) ? 'main.rs' : 'example.rs';
      return '```' + lang + ' title="' + (named?.[1] ?? fallback) + '"\n' + (named ? code.slice(named[0].length) : code) + '```';
    })
    .replace(/README\.md/g, 'architecture.md');
  // Published crates get install instructions. zenuro-cli is not on crates.io.
  if (/^zenuro(-[a-z]+)?\.md$/.test(path) && path !== 'zenuro-cli.md') {
    const crate = basename(path, '.md');
    text = '## Installation\n\n```sh title="terminal"\ncargo add ' + crate + '\n```\n\n[View ' + crate + ' on crates.io](https://crates.io/crates/' + crate + ')\n\n' + text;
  }
  write(path === 'README.md' ? 'architecture.md' : path, page(title, text, descriptions[path]));
}

const indexBody = [
  'Zenuro is a modular, Rust-native machine learning framework for tensors, automatic differentiation, neural networks, data processing, and model inference.',
  '',
  '## Installation',
  '',
  'Install Rust and Cargo with [rustup](https://rustup.rs/) if you do not already have them. Create a Rust project:',
  '',
  '```sh title="terminal"',
  'cargo new my-ml-project',
  'cd my-ml-project',
  '```',
  '',
  'Add Zenuro from crates.io:',
  '',
  '```sh title="terminal"',
  'cargo add zenuro',
  '```',
  '',
  'Or use the GitHub repository directly:',
  '',
  '```sh title="terminal"',
  'git clone https://github.com/prasunghimire404/Zenuro.git',
  '```',
  '',
  'Check the dependency, then try the umbrella crate from `src/main.rs`:',
  '',
  '```sh title="terminal"',
  'cargo check',
  '```',
  '',
  '```rust title="src/main.rs"',
  'use zenuro::prelude::*;',
  '',
  'fn main() -> Result<()> {',
  '    let values = tensor(&[0.0, 1.0, 1.0, 0.0], &[2, 2])?;',
  '    println!("{values}");',
  '    Ok(())',
  '}',
  '```',
  '',
  'For a smaller dependency set, choose a focused crate such as `zenuro-tensor` or `zenuro-data`. See the [package guide](./zenuro.md), [architecture](./architecture.md), and [tech stack](./tech-stack.md).',
].join('\n');
write('index.md', page('Introduction', indexBody, descriptions['index']));
write('tech-stack.md', page('Tech stack', [
  '| Area | Technology |', '| --- | --- |',
  '| Framework | Rust 2021 Cargo workspace |',
  '| GPU | wgpu with WGSL kernels |',
  '| Serving | axum and tokio |',
  '| Data | csv, Parquet and Arrow |',
  '| Tokenization | Hugging Face tokenizers |',
  '| This site | Next.js, Fumadocs, Tailwind, Lucide, Bun |', '',
].join('\n'), descriptions['tech-stack.md']));

const groups: [string, string, string[]][] = [
  ['Rocket', 'Get started', ['index', 'tech-stack', 'architecture', 'environment', 'zenuro-cli']],
  ['Umbrella', 'Umbrella package', ['zenuro']],
  ['Cpu', 'Core', ['zenuro-core', 'zenuro-math', 'zenuro-tensor', 'zenuro-gpu', 'zenuro-autograd']],
  ['BrainCircuit', 'Models and training', ['zenuro-nn', 'zenuro-loss', 'zenuro-optim', 'zenuro-train', 'zenuro-classic', 'zenuro-vision', 'zenuro-transformer']],
  ['Database', 'Data and language', ['zenuro-data', 'zenuro-preprocess', 'zenuro-stats', 'zenuro-nlp', 'zenuro-tokenizer']],
  ['Server', 'Deployment', ['zenuro-io', 'zenuro-infer', 'zenuro-quant', 'zenuro-registry', 'zenuro-serve', 'zenuro-dist']],
  ['ChartLine', 'Visualization', ['zenuro-metrics', 'zenuro-monitor', 'zenuro-track', 'zenuro-plot']],
  ['PencilRuler', 'Design', ['design', 'decisions']],
  ['FolderKanban', 'Project', ['benchmarks', 'journal']],
];
const exists = (p: string) => existsSync(join(to, p)) || existsSync(join(to, p + '.md'));
const pages = groups.flatMap(([icon, name, items]) => {
  const found = items.filter(exists);
  return found.length ? ['---[' + icon + ']' + name + '---', ...found] : [];
});
// '...' keeps new, ungrouped docs visible
write('meta.json', JSON.stringify({ pages: [...pages, '...'] }));
