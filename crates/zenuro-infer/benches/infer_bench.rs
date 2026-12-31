use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::hint::black_box;
use zenuro_core::Device;
use zenuro_infer::Predictor;
use zenuro_nn::{Linear, Module, ReLU, Sequential};
use zenuro_tensor::Tensor;

fn bench_inference(c: &mut Criterion) {
    let mut model = Sequential::new()
        .add(Linear::with_seed(64, 128, 1).unwrap())
        .add(ReLU)
        .add(Linear::with_seed(128, 10, 2).unwrap());
    model.to(Device::Cpu).unwrap();
    let predictor = Predictor::new(model, None);

    let mut group = c.benchmark_group("infer_mlp_64_128_10");
    for bs in [1usize, 32, 128] {
        let x = Tensor::ones(&[bs, 64]).on(Device::Cpu).unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(bs), &bs, |b, _| {
            b.iter(|| {
                let y = predictor.predict(black_box(&x)).unwrap();
                black_box(y.numel())
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_inference);
criterion_main!(benches);
