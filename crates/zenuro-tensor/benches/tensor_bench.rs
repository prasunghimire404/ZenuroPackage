use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use zenuro_core::Device;
use zenuro_tensor::Tensor;

fn bench_matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("tensor_matmul");
    for size in [16usize, 64, 128, 256] {
        let a = Tensor::rand(&[size, size], Some(42))
            .on(Device::Cpu)
            .unwrap();
        let b = Tensor::rand(&[size, size], Some(43))
            .on(Device::Cpu)
            .unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |bencher, _| {
            bencher.iter(|| a.matmul(&b).unwrap());
        });
    }
    group.finish();
}

fn bench_broadcast_add(c: &mut Criterion) {
    let a = Tensor::rand(&[128, 128], Some(1)).on(Device::Cpu).unwrap();
    let b = Tensor::rand(&[1, 128], Some(2)).on(Device::Cpu).unwrap();
    c.bench_function("tensor_broadcast_add_128x128", |bencher| {
        bencher.iter(|| a.add(&b).unwrap());
    });
}

criterion_group!(benches, bench_matmul, bench_broadcast_add);
criterion_main!(benches);
