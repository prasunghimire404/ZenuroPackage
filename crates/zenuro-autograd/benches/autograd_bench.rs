use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::hint::black_box;
use zenuro_autograd::Var;
use zenuro_tensor::Tensor;

fn bench_autograd_mlp_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("autograd_forward_backward");
    for dim in [32usize, 128] {
        let x = Var::new(Tensor::randn(&[32, dim], Some(1)), false);
        let w = Var::param(Tensor::randn(&[dim, dim], Some(2)));
        let target = Var::new(Tensor::zeros(&[32, dim]), false);
        group.bench_with_input(BenchmarkId::from_parameter(dim), &dim, |b, _| {
            b.iter(|| {
                w.zero_grad();
                let pred = x.matmul(black_box(&w)).unwrap().tanh();
                let diff = pred.sub(&target).unwrap();
                let loss = diff.mul(&diff).unwrap().mean_all().unwrap();
                loss.backward().unwrap();
                black_box(w.grad().unwrap().numel())
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_autograd_mlp_step);
criterion_main!(benches);
