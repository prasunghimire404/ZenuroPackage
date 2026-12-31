use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::hint::black_box;
use zenuro_autograd::{no_grad, Var};
use zenuro_nn::{Linear, Module, Sequential, GELU};
use zenuro_tensor::Tensor;

fn bench_nn_forward(c: &mut Criterion) {
    let net = Sequential::new()
        .add(Linear::with_seed(64, 256, 11).unwrap())
        .add(GELU)
        .add(Linear::with_seed(256, 64, 12).unwrap());

    let mut group = c.benchmark_group("nn_mlp_forward");
    for bs in [16usize, 64] {
        let x = Var::new(Tensor::randn(&[bs, 64], Some(3)), false);
        group.bench_with_input(BenchmarkId::from_parameter(bs), &bs, |b, _| {
            b.iter(|| {
                no_grad(|| {
                    let y = net.forward(black_box(&x)).unwrap();
                    black_box(y.data().numel())
                })
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_nn_forward);
criterion_main!(benches);
