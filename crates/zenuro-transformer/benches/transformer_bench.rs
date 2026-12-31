use criterion::{criterion_group, criterion_main, Criterion};
use std::hint::black_box;
use zenuro_transformer::{SamplingStrategy, SmallLanguageModel, TransformerConfig};

fn bench_transformer_generation(c: &mut Criterion) {
    let cfg = TransformerConfig {
        vocab_size: 64,
        d_model: 32,
        n_heads: 4,
        n_layers: 2,
        d_ff: 64,
        max_seq_len: 64,
        dropout: 0.0,
        seed: Some(7),
    };
    let mut model = SmallLanguageModel::new(cfg).unwrap();
    let prompt = [1usize, 2, 3, 4];

    let mut group = c.benchmark_group("transformer_generate_24_tokens");
    group.bench_function("uncached", |b| {
        b.iter(|| {
            let seq = model
                .generate(black_box(&prompt), 24, SamplingStrategy::Greedy, Some(42))
                .unwrap();
            black_box(seq.len())
        });
    });
    group.bench_function("kv_cached", |b| {
        b.iter(|| {
            let seq = model
                .generate_cached(black_box(&prompt), 24, SamplingStrategy::Greedy, Some(42))
                .unwrap();
            black_box(seq.len())
        });
    });
    group.finish();
}

criterion_group!(benches, bench_transformer_generation);
criterion_main!(benches);
