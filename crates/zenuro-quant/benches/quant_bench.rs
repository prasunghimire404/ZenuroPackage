use criterion::{criterion_group, criterion_main, Criterion};
use std::hint::black_box;
use zenuro_autograd::Var;
use zenuro_core::Device;
use zenuro_nn::{Linear, Module};
use zenuro_quant::QuantizedLinear;
use zenuro_tensor::Tensor;

fn bench_quantized_vs_f64(c: &mut Criterion) {
    let mut layer = Linear::with_seed(128, 64, 7).unwrap();
    layer.to(Device::Cpu).unwrap();
    let q_layer = QuantizedLinear::from_linear(&layer).unwrap();
    let x = Tensor::ones(&[32, 128]).on(Device::Cpu).unwrap();
    let x_var = Var::from_tensor(x.clone());

    c.bench_function("linear_f64_32x128_64", |b| {
        b.iter(|| {
            let y = layer.forward(black_box(&x_var)).unwrap();
            black_box(y.numel())
        });
    });

    c.bench_function("linear_int8_32x128_64", |b| {
        b.iter(|| {
            let y = q_layer.forward(black_box(&x)).unwrap();
            black_box(y.numel())
        });
    });
}

criterion_group!(benches, bench_quantized_vs_f64);
criterion_main!(benches);
