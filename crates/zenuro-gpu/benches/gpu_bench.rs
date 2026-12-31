use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use zenuro_gpu::{Backend, CpuBackend, WgpuBackend};

fn bench_cpu_vs_gpu_matmul(c: &mut Criterion) {
    let cpu = CpuBackend::new();
    let gpu = WgpuBackend::new(0).ok();

    let mut group = c.benchmark_group("cpu_vs_gpu_matmul_f32");
    for size in [128usize, 256, 512] {
        let a: Vec<f32> = (0..size * size).map(|i| ((i % 13) as f32) * 0.05).collect();
        let b: Vec<f32> = (0..size * size).map(|i| ((i % 11) as f32) * 0.05).collect();

        group.bench_with_input(BenchmarkId::new("cpu", size), &size, |bencher, &s| {
            bencher.iter(|| cpu.matmul(&a, &b, s, s, s).unwrap());
        });

        if let Some(ref g) = gpu {
            group.bench_with_input(
                BenchmarkId::new("gpu_with_transfer", size),
                &size,
                |bencher, &s| {
                    bencher.iter(|| g.matmul(&a, &b, s, s, s).unwrap());
                },
            );

            let ba = g.upload(&a).unwrap();
            let bb = g.upload(&b).unwrap();
            group.bench_with_input(
                BenchmarkId::new("gpu_kernel_only", size),
                &size,
                |bencher, &s| {
                    bencher.iter(|| g.matmul_buf(&ba, &bb, s, s, s).unwrap());
                },
            );
        }
    }
    group.finish();
}

criterion_group!(benches, bench_cpu_vs_gpu_matmul);
criterion_main!(benches);
